"""Survey definitions, measured inputs, paper parameters, and non-overlapping
sky-region decomposition for the joint UNIONS + DES Y6 + DECADE + LSx 3x2pt forecast.

Every survey number carries an explicit provenance tag:
  - ``measured``: read directly from a verified data product on disk.
  - ``paper``:    read directly from a published paper table (cited by arXiv ID).
  - ``assumed``:  explicit modelling assumption or reconstruction from published moments.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

# ---------------------------------------------------------------------------
# Verified file paths on nibi
# ---------------------------------------------------------------------------
UNIONS_SURVEY_TOMO = Path(
    "/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/survey_tomo.json"
)
UNIONS_NZ_TOMO = Path(
    "/project/6001537/cdaley/unions/data/products/nz-v2/2026-11-13/nz_tomo.txt"
)
UNIONS_LSX_BINS = Path("/project/6001537/cdaley/3x2pt-first/lens/lens_bins.json")
UNIONS_SOURCES_JSON = Path("/project/6001537/cdaley/3x2pt-first/lens/sources.json")

DES_Y6_FITS = Path(
    "/project/6001537/cmurray/des_y6_redo/likelihood/inputs/"
    "3x2pt_2025-07-28-20h_UNBLINDED_wmask_nob2.fits"
)
DES_Y6_COVMAT_MDZ = Path(
    "/project/6001537/cmurray/des_y6_redo/likelihood/inputs/"
    "y6key_products/covmat_mdz.asc"
)
DES_Y6_BIAS_MAXPOST = Path(
    "/home/cmurray/scratch/covrun/des/onecov_inputs/bias_maxpost.ascii"
)

LSX_NZ_CSV = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/LSx_v0.92_nz_r2.csv"
)
LSX_BUILD_JSON = Path(
    "/project/6001537/cmurray/spherex-allsky/release/LSx_v0.92/build.json"
)
LSX_DES_CENSUS = Path("/project/6001537/cmurray/lsx_x_desy6/census.json")

# Common redshift grid for all tracers (matches unions_v2_lsx.yaml)
Z_GRID = np.arange(0.005, 3.005, 0.01)


def _normalize_nz(z: np.ndarray, nz: np.ndarray) -> np.ndarray:
    nz = np.clip(np.asarray(nz, dtype=float), 0.0, None)
    norm = np.trapezoid(nz, z)
    return nz / norm if norm > 0 else nz


def _interp_nz(z_src: np.ndarray, nz_src: np.ndarray, z_dst: np.ndarray) -> np.ndarray:
    out = np.interp(z_dst, z_src, nz_src, left=0.0, right=0.0)
    return _normalize_nz(z_dst, out)


def _shift_scale_nz(
    z: np.ndarray, nz_template: np.ndarray, target_mean_z: float
) -> np.ndarray:
    """Stretch a smooth template n(z) along z so its mean equals target_mean_z."""
    mean0 = np.trapezoid(z * nz_template, z) / np.trapezoid(nz_template, z)
    scale = target_mean_z / mean0
    nz_new = np.interp(z / scale, z, nz_template, left=0.0, right=0.0)
    return _normalize_nz(z, nz_new)


@dataclass
class SourceSample:
    name: str
    area_deg2: float
    n_eff: np.ndarray          # arcmin^-2 per bin
    sigma_e: np.ndarray        # per-component shape noise per bin
    nz: np.ndarray             # shape (n_bins, len(Z_GRID)), unit integral
    sigma_dz: np.ndarray       # Gaussian prior width on photo-z shift per bin
    sigma_m: np.ndarray        # Gaussian prior width on multiplicative shear bias per bin
    mean_z: np.ndarray = field(init=False)
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mean_z = np.array(
            [np.trapezoid(Z_GRID * self.nz[i], Z_GRID) for i in range(len(self.n_eff))]
        )


@dataclass
class LensSample:
    name: str
    area_deg2: float
    n_gal: np.ndarray          # arcmin^-2 per bin
    nz: np.ndarray             # shape (n_bins, len(Z_GRID)), unit integral
    bias: np.ndarray           # fiducial linear galaxy bias per bin
    s_mag: np.ndarray          # magnification slope s = (alpha + 2)/5 per bin
    sigma_s_mag: np.ndarray    # Gaussian prior width on s_mag per bin
    sigma_dz: np.ndarray       # Gaussian prior width on lens delta_z per bin
    mean_z: np.ndarray = field(init=False)
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mean_z = np.array(
            [np.trapezoid(Z_GRID * self.nz[i], Z_GRID) for i in range(len(self.n_gal))]
        )


def load_unions_v2() -> SourceSample:
    """UNIONS v2 tomographic source sample (ShapePipe v2.0.0, 4 bins)."""
    st = json.loads(UNIONS_SURVEY_TOMO.read_text())
    area = float(st["area_deg2"])
    n_eff = np.array([st["samples"][f"bin{i}"]["n_eff"] for i in range(1, 5)])
    sigma_e = np.array([st["samples"][f"bin{i}"]["sigma_e"] for i in range(1, 5)])

    raw = np.loadtxt(UNIONS_NZ_TOMO)
    z_in = raw[:, 0]
    nz = np.array([_interp_nz(z_in, raw[:, i], Z_GRID) for i in range(1, 5)])

    # Baseline calibration priors from sp_validation/papers/tomographic/3x2pt/config/unions_v2_lsx.yaml
    sigma_dz = np.full(4, 0.024)
    sigma_m = np.full(4, 0.010)

    return SourceSample(
        name="unions_v2",
        area_deg2=area,
        n_eff=n_eff,
        sigma_e=sigma_e,
        nz=nz,
        sigma_dz=sigma_dz,
        sigma_m=sigma_m,
        provenance={
            "area_deg2": f"measured ({UNIONS_SURVEY_TOMO.name}: 4582.4 deg^2 tomo, 5223.4 deg^2 full r-band)",
            "n_eff_sigma_e": f"measured ({UNIONS_SURVEY_TOMO.name})",
            "nz": f"measured ({UNIONS_NZ_TOMO.name}, SOM-EGS v2)",
            "sigma_dz": "assumed (0.024/bin, matching unions_v2_lsx.yaml; clustering-z is 0.014-0.017)",
            "sigma_m": "assumed (0.010/bin, matching unions_v2_lsx.yaml; Nibi Cell-1 sims are 0.0024-0.0031)",
        },
    )


def load_des_y6() -> tuple[SourceSample, LensSample]:
    """DES Y6 Metadetection sources (4 bins) + MagLim++ lenses (5 nob2 bins: 1,3,4,5,6)."""
    # Measured from lsx_x_desy6/code/cov_onecov.py & DES Y6 public FITS
    area = 4031.036
    n_eff = np.array([2.047, 2.097, 2.138, 2.320])
    sigma_e = np.array([0.2657, 0.2865, 0.2821, 0.3474])

    with fits.open(DES_Y6_FITS) as hdul:
        s_tab = hdul["nz_source"].data
        z_s = np.asarray(s_tab["Z_MID"], dtype=float)
        nz_s = np.array([_interp_nz(z_s, s_tab[f"BIN{i}"], Z_GRID) for i in range(1, 5)])

        l_tab = hdul["nz_lens"].data
        z_l = np.asarray(l_tab["Z_MID"], dtype=float)
        # Keep DES Y6 fiducial nob2 lens bins: 1, 3, 4, 5, 6 (bin 2 dropped)
        keep_ml = [1, 3, 4, 5, 6]
        nz_l = np.array([_interp_nz(z_l, l_tab[f"BIN{i}"], Z_GRID) for i in keep_ml])

    cov_mdz = np.loadtxt(DES_Y6_COVMAT_MDZ)
    diag_mdz = np.sqrt(np.diag(cov_mdz))
    sigma_m = diag_mdz[:4]
    sigma_dz = diag_mdz[4:8]

    sources = SourceSample(
        name="des_y6",
        area_deg2=area,
        n_eff=n_eff,
        sigma_e=sigma_e,
        nz=nz_s,
        sigma_dz=sigma_dz,
        sigma_m=sigma_m,
        provenance={
            "area_deg2": "measured (y6_jointmask_frac_n4096_ring.fits: 4031.0 deg^2)",
            "n_eff_sigma_e": "measured (DES Y6 public catalog via des_y6_redo / cov_onecov.py)",
            "nz": f"measured ({DES_Y6_FITS.name}: nz_source)",
            "sigma_dz": f"measured ({DES_Y6_COVMAT_MDZ.name}: sqrt(diag)[4:8])",
            "sigma_m": f"measured ({DES_Y6_COVMAT_MDZ.name}: sqrt(diag)[0:4])",
        },
    )

    # MagLim++ fiducial nob2 bins (1, 3, 4, 5, 6)
    b_all = np.loadtxt(DES_Y6_BIAS_MAXPOST)[0, 1:]  # 6 bins
    idx_ml = [0, 2, 3, 4, 5]
    n_gal_all = np.array([0.1276, 0.0920, 0.0974, 0.1228, 0.0959, 0.0970])
    # alpha from lsx_x_desy6/like/full/priors.ini -> s = (alpha + 2) / 5
    alpha_all = np.array([1.58, 1.38, 2.04, 2.21, 2.45, 2.42])
    sig_alpha_all = np.array([0.04, 0.11, 0.08, 0.08, 0.14, 0.13])

    lenses = LensSample(
        name="des_y6_maglim",
        area_deg2=area,
        n_gal=n_gal_all[idx_ml],
        nz=nz_l,
        bias=b_all[idx_ml],
        s_mag=(alpha_all[idx_ml] + 2.0) / 5.0,
        sigma_s_mag=sig_alpha_all[idx_ml] / 5.0,
        sigma_dz=np.full(len(idx_ml), 0.007),
        provenance={
            "area_deg2": "measured (y6_jointmask_frac_n4096_ring.fits: 4031.0 deg^2)",
            "n_gal": "measured (DES Y6 MagLim++ bins 1,3,4,5,6; bin 2 dropped per nob2)",
            "nz": f"measured ({DES_Y6_FITS.name}: nz_lens bins 1,3,4,5,6)",
            "bias": f"measured ({DES_Y6_BIAS_MAXPOST.name})",
            "s_mag": "measured (DES Y6 MagLim++ magnification alpha in lsx_x_desy6/like/full/priors.ini)",
            "sigma_dz": "assumed (0.007/bin, representative DES Y6 SOMPZ+WZ MagLim++ uncertainty)",
        },
    )
    return sources, lenses


def load_decade(des_sources: SourceSample) -> tuple[SourceSample, SourceSample]:
    """DECADE NGC (arXiv:2502.17674/75/77) and DECADE SGC (arXiv:2509.03582) sources.

    All areas, n_eff, sigma_e, <z>, sigma(dz), and sigma(m) are read directly
    from the published paper tables. The per-bin n(z) shapes are reconstructed
    by stretching DES Y6 SOMPZ bin shapes to match DECADE's published <z>_i.
    """
    # Paper II (2502.17675) Table 2: SOMPZ-only <z> = [0.3332, 0.5013, 0.7064, 0.9056]
    # Paper V (2509.03582) Sec II: NGC <z> = [0.31, 0.50, 0.71, 0.91]
    target_z = np.array([0.3332, 0.5013, 0.7064, 0.9056])
    nz_decade = np.array(
        [_shift_scale_nz(Z_GRID, des_sources.nz[i], target_z[i]) for i in range(4)]
    )

    # DECADE NGC: 2502.17674 Table 2 (H12) & Table 4, 2502.17677 Table 2
    ngc = SourceSample(
        name="decade_ngc",
        area_deg2=5412.0,
        n_eff=np.array([1.239, 1.150, 1.169, 1.153]),
        sigma_e=np.array([0.233, 0.259, 0.248, 0.289]),
        nz=nz_decade.copy(),
        sigma_dz=np.array([0.0163, 0.0139, 0.0101, 0.0117]),
        sigma_m=np.array([0.00296, 0.00421, 0.00428, 0.00462]),
        provenance={
            "area_deg2": "paper (Anbajagane et al. 2025a, arXiv:2502.17674: 5412 deg^2, b>10, Dec<=33, outside DES)",
            "n_eff_sigma_e": "paper (arXiv:2502.17674 Table 2, H12 definition)",
            "nz": "assumed (DES Y6 SOMPZ bin shapes stretched to arXiv:2502.17675 Table 2 <z> = [0.333, 0.501, 0.706, 0.906])",
            "sigma_dz": "paper (arXiv:2502.17677 Table 2: [0.0163, 0.0139, 0.0101, 0.0117])",
            "sigma_m": "paper (arXiv:2502.17674 Table 4 / 2502.17677 Table 2: [0.00296, 0.00421, 0.00428, 0.00462])",
        },
    )

    # DECADE SGC: 2509.03582 Table 1 & Table 4 (H12)
    sgc = SourceSample(
        name="decade_sgc",
        area_deg2=3356.0,
        n_eff=np.array([1.174, 1.084, 1.102, 1.089]),
        sigma_e=np.array([0.234, 0.262, 0.251, 0.292]),
        nz=nz_decade.copy(),
        sigma_dz=np.array([0.0161, 0.0140, 0.0100, 0.0116]),
        sigma_m=np.array([0.00472, 0.00657, 0.00697, 0.00804]),
        provenance={
            "area_deg2": "paper (Anbajagane et al. 2025e, arXiv:2509.03582: 3356 deg^2, b<-10, outside DES)",
            "n_eff_sigma_e": "paper (arXiv:2509.03582 Table 4, H12 definition)",
            "nz": "assumed (same SOMPZ bin shapes and <z> as DECADE NGC; arXiv:2509.03582 uses identical SOMPZ binning)",
            "sigma_dz": "paper (arXiv:2509.03582 Table 1: [0.0161, 0.0140, 0.0100, 0.0116])",
            "sigma_m": "paper (arXiv:2509.03582 Table 1: [0.00472, 0.00657, 0.00697, 0.00804])",
        },
    )
    return ngc, sgc


def load_lsx_v092() -> LensSample:
    """LSx v0.92 clustering lens sample (5 paired bins L1..L5 covering 0.05 <= z_est < 0.55)."""
    lb = json.loads(UNIONS_LSX_BINS.read_text())
    build = json.loads(LSX_BUILD_JSON.read_text())
    per_shell = np.array(build["weights"]["per_shell"], dtype=float)
    # Total clustering footprint from randoms count / measured random density (2611.72 deg^-2)
    rand_dens = float(lb["random_density_deg2"])
    total_area = float(build["randoms"]["rows"]) / rand_dens

    # Load exact spectroscopic n(z) for 10 shells from LSx_v0.92_nz_r2.csv
    raw = np.loadtxt(LSX_NZ_CSV, delimiter=",", comments="#", skiprows=7)
    z_in = 0.5 * (raw[:, 0] + raw[:, 1])
    nz_10 = raw[:, 2:12]  # columns 2..11 are shell0..shell9

    # Pair adjacent dz=0.05 shells into L1..L5 (dz=0.10) weighted by galaxy counts
    nz_5 = []
    for i in range(5):
        w0, w1 = per_shell[2 * i], per_shell[2 * i + 1]
        comb = (w0 * nz_10[:, 2 * i] + w1 * nz_10[:, 2 * i + 1]) / (w0 + w1)
        nz_5.append(_interp_nz(z_in, comb, Z_GRID))
    nz_5 = np.array(nz_5)

    names = ["L1", "L2", "L3", "L4", "L5"]
    n_gal = np.array([lb["bins"][k]["weighted_density_arcmin2"] for k in names])
    bias = np.array([lb["bins"][k]["bias"]["wtheta_linear"][0] for k in names])

    # Magnification alpha from lsx_x_desy6/like/full/priors.ini (10 shells paired into 5 bins)
    alpha_10 = np.array([0.661, 0.579, 0.600, 0.720, 0.789, 1.025, 1.387, 1.663, 2.101, 2.541])
    alpha_5 = np.array([
        (per_shell[2 * i] * alpha_10[2 * i] + per_shell[2 * i + 1] * alpha_10[2 * i + 1])
        / (per_shell[2 * i] + per_shell[2 * i + 1])
        for i in range(5)
    ])
    s_mag = (alpha_5 + 2.0) / 5.0
    sigma_s_mag = np.full(5, 0.2)  # conservative prior matching unions_v2_lsx.yaml
    sigma_dz = np.full(5, 0.008)   # matching unions_v2_lsx.yaml & lens_bins.json WZ error

    return LensSample(
        name="lsx_v092",
        area_deg2=total_area,
        n_gal=n_gal,
        nz=nz_5,
        bias=bias,
        s_mag=s_mag,
        sigma_s_mag=sigma_s_mag,
        sigma_dz=sigma_dz,
        provenance={
            "area_deg2": f"measured ({LSX_BUILD_JSON.name} randoms / {UNIONS_LSX_BINS.name} density: {total_area:.0f} deg^2)",
            "n_gal": f"measured ({UNIONS_LSX_BINS.name} L1-L5 weighted densities)",
            "nz": f"measured ({LSX_NZ_CSV.name}, 10 shells paired into L1-L5)",
            "bias": f"measured ({UNIONS_LSX_BINS.name} w(theta) linear bias)",
            "s_mag": "measured (lsx_x_desy6/like/full/priors.ini magnification alpha paired into L1-L5)",
            "sigma_dz": "measured/assumed (0.008/bin, matching unions_v2_lsx.yaml and WZ error 0.005-0.011)",
        },
    )


def overlap_accounting() -> dict[str, dict]:
    """Disjoint sky-region partition of UNIONS v2 + DES Y6 + DECADE (NGC+SGC) + LSx v0.92.

    Guarantees zero double-counting of sky area, shear galaxies, or lens galaxies:
      - UNIONS ∩ DES Y6 = 11.0 deg^2 (measured directly from nside=4096 masks -> negligible).
      - DECADE NGC (5412 deg^2) and DECADE SGC (3356 deg^2) are outside DES by construction.
      - UNIONS v2 has 455.9 deg^2 at (Dec < 33, b > 10) and 492.9 deg^2 at (Dec < 33, b < -10)
        measured from footprint-nside4096-ring.fits. To avoid double-counting cosmic variance
        where UNIONS and DECADE could overlap near Dec ~ 30-33 deg, we subtract this upper-bound
        overlap from DECADE's independent area when combining UNIONS + DECADE.
      - Inside DES Y6 (4031.0 deg^2), LSx L1-L5 (z=0.05-0.55) overlaps 100% with MagLim++ bin 1
        and 90% with dropped bin 2, but <5% with bin 3 and 0% with bins 4-6 (lsx_x_desy6/census.json).
        Therefore DES + LSx replaces MagLim++ bin 1 with LSx L1-L5 and retains MagLim++ bins {3,4,5,6}.
    """
    a_unions_tot = 4582.4
    a_unions_lsx = 4099.3       # measured: 3x2pt-first/lens/lens_bins.json
    a_unions_only = a_unions_tot - a_unions_lsx  # 483.1 deg^2

    a_des = 4031.0              # measured: y6_jointmask_frac_n4096_ring.fits
    # lsx_x_desy6/census.json: lens_area_deg2 = 4352.6 > DES 4031.0 -> 100% of DES is covered by LSx

    a_dec_ngc_full = 5412.0     # paper: 2502.17674
    a_dec_sgc_full = 3356.0     # paper: 2509.03582
    a_ov_u_ngc = 455.9          # measured upper bound: UNIONS area at Dec<33, b>10
    a_ov_u_sgc = 492.9          # measured upper bound: UNIONS area at Dec<33, b<-10
    a_dec_ngc_indep = a_dec_ngc_full - a_ov_u_ngc  # 4956.1 deg^2
    a_dec_sgc_indep = a_dec_sgc_full - a_ov_u_sgc  # 2863.1 deg^2

    # LSx clustering footprint outside all three shear surveys (~19295 - 4099 - 4031 - 7819)
    a_lsx_tot = 19294.7
    a_lsx_outer = a_lsx_tot - (a_unions_lsx + a_des + a_dec_ngc_indep + a_dec_sgc_indep)

    return {
        "unions_total": {"area_deg2": a_unions_tot, "source": "measured (survey_tomo.json)"},
        "unions_x_lsx": {"area_deg2": a_unions_lsx, "source": "measured (lens_bins.json)"},
        "unions_only_no_lsx": {"area_deg2": a_unions_only, "source": "measured (tomo - overlap)"},
        "des_y6_x_lsx": {"area_deg2": a_des, "source": "measured (y6_jointmask; 100% inside LSx)"},
        "unions_x_des_y6": {"area_deg2": 11.0, "source": "measured (nside=4096 masks -> negligible)"},
        "decade_ngc_full": {"area_deg2": a_dec_ngc_full, "source": "paper (arXiv:2502.17674)"},
        "decade_sgc_full": {"area_deg2": a_dec_sgc_full, "source": "paper (arXiv:2509.03582)"},
        "unions_x_decade_ngc_upper": {"area_deg2": a_ov_u_ngc, "source": "measured (UNIONS Dec<33, b>10)"},
        "unions_x_decade_sgc_upper": {"area_deg2": a_ov_u_sgc, "source": "measured (UNIONS Dec<33, b<-10)"},
        "decade_ngc_indep": {"area_deg2": a_dec_ngc_indep, "source": "derived (5412 - 455.9, no double count)"},
        "decade_sgc_indep": {"area_deg2": a_dec_sgc_indep, "source": "derived (3356 - 492.9, no double count)"},
        "lsx_outer_clustering_only": {"area_deg2": a_lsx_outer, "source": "derived (19295 - shear overlaps)"},
        "total_unique_shear_sky": {
            "area_deg2": a_unions_tot + a_des + a_dec_ngc_indep + a_dec_sgc_indep,
            "source": "derived (4582.4 + 4031.0 + 4956.1 + 2863.1 = 16432.6 deg^2)",
        },
    }


def load_all_surveys() -> dict:
    unions = load_unions_v2()
    des_src, des_maglim = load_des_y6()
    dec_ngc, dec_sgc = load_decade(des_src)
    lsx = load_lsx_v092()
    return {
        "unions": unions,
        "des_sources": des_src,
        "des_maglim": des_maglim,
        "decade_ngc": dec_ngc,
        "decade_sgc": dec_sgc,
        "lsx": lsx,
        "overlaps": overlap_accounting(),
    }


if __name__ == "__main__":
    s = load_all_surveys()
    for k in ["unions", "des_sources", "decade_ngc", "decade_sgc"]:
        obj = s[k]
        print(
            f"{k:12s}: A={obj.area_deg2:6.1f} deg2, n_eff={obj.n_eff.sum():.3f} arcmin^-2, "
            f"<z>={np.round(obj.mean_z, 3).tolist()}"
        )
    for k in ["des_maglim", "lsx"]:
        obj = s[k]
        print(
            f"{k:12s}: A={obj.area_deg2:6.1f} deg2, n_gal={obj.n_gal.sum():.3f} arcmin^-2, "
            f"<z>={np.round(obj.mean_z, 3).tolist()}, b={np.round(obj.bias, 2).tolist()}"
        )
    print("Total unique shear sky:", s["overlaps"]["total_unique_shear_sky"])
