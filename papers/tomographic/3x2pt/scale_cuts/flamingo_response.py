# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "FlamingoBaryonResponseEmulator==1.1.0",
#   "BCemu>=2.0",
#   "numpy",
#   "scipy",
# ]
# ///
"""Multi-simulation and observational baryonic suppression of the matter power
spectrum ``S(z, k) = P_hydro / P_gravity-only``, saved as one table for
``unions.py`` and per-bin scale-cut validation.

    uv run flamingo_response.py flamingo_response.npz \
        --des-tables /path/to/csl-des/structure/baryon_power_scaling/data

Grid: ``k`` in h/Mpc (90 log-spaced points from 0.03 to 30 h/Mpc), ``z`` (25
points from 0 to 3), and one ``(n_z, n_k)`` array of ``P_baryon / P_DMO`` per
model:

- **FLAMINGO** (Schaye et al. 2023, arXiv:2306.04024; Schaller et al. 2024,
  arXiv:2410.17109; ``FlamingoBaryonResponseEmulator==1.1.0``):
  ``fiducial`` (calibrated L1_m9), ``strong`` (``fgas-8sigma``),
  ``weak`` (``fgas+2sigma``), ``flamingo_fgas_m4sigma`` (``fgas-4sigma``),
  ``flamingo_jet`` (collimated AGN jets, ``jet=1``),
  ``flamingo_jet_fgas_m4sigma`` (jets + ``fgas-4sigma``), and
  ``flamingo_mstar_m1sigma`` (stellar mass function ``-1sigma``).
- **Classic hydrodynamical suites** (DES CosmoSIS ``logPkRatio_*.dat`` tables,
  ``log10(k [h/Mpc])`` and ``log10(P_hydro/P_DMO)``):
  ``owls_agn`` (OWLS-AGN; van Daalen et al. 2011, arXiv:1104.1174; DES Y3
  Krause et al. 2021, arXiv:2105.13548),
  ``bahamas_7p8`` (BAHAMAS ``log10 T_AGN = 7.8``; McCarthy et al. 2017,
  arXiv:1603.02702),
  ``bahamas_8p0`` (BAHAMAS ``log10 T_AGN = 8.0``; McCarthy et al. 2018,
  arXiv:1712.02411), and
  ``cowls_agn_8p5`` (cosmo-OWLS AGN ``T8.5``; Le Brun et al. 2014,
  arXiv:1312.5462).
- **Redshift-growing observational baryonification** (Schneider et al. 2026,
  arXiv:2612.22829; ``BCemu2025``):
  ``schneider26_ksz`` (ACT DR6 x DESI DR2 kSZ linear parameter evolution,
  clamped above ``z = 1.01``),
  ``schneider26_xray`` (eFEDS + CHEX-MATE X-ray linear evolution, clamped
  above ``z = 0.70``), and
  ``schneider26_const_bfc`` (redshift-independent baryonification gas
  parameters whose power suppression still strengthens from ``z = 0`` to 1).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from FlamingoBaryonResponseEmulator import FlamingoBaryonResponseEmulator
from scipy.interpolate import RegularGridInterpolator

#: FLAMINGO emulator models: name -> (sigma_gas, sigma_star, jet).
FLAMINGO_MODELS: dict[str, tuple[float, float, float]] = {
    "fiducial": (0.0, 0.0, 0.0),
    "strong": (-8.0, 0.0, 0.0),
    "weak": (2.0, 0.0, 0.0),
    "flamingo_fgas_m4sigma": (-4.0, 0.0, 0.0),
    "flamingo_jet": (0.0, 0.0, 1.0),
    "flamingo_jet_fgas_m4sigma": (-4.0, 0.0, 1.0),
    "flamingo_mstar_m1sigma": (0.0, -1.0, 0.0),
}

#: DES CosmoSIS ``logPkRatio_*.dat`` tables (base-10 log k [h/Mpc] and base-10 log S).
DES_HYDRO_TABLES: dict[str, str] = {
    "owls_agn": "logPkRatio_owls_AGN.dat",
    "bahamas_7p8": "logPkRatio_BAHAMAS_nu0_WMAP9_L400N1024.dat",
    "bahamas_8p0": "logPkRatio_BAHAMAS_T8.0_WMAP9_L400N1024.dat",
    "cowls_agn_8p5": "logPkRatio_cowls_AGN_Mseed800_T8.5_WMAP7_L100N512.dat",
}

DEFAULT_DES_TABLES_DIR = Path(
    "/n17data/cdaley/unions/3x2pt/theory/csl-des/structure/baryon_power_scaling/data"
)


def _load_des_log10_table(
    path: Path, z_out: np.ndarray, k_out: np.ndarray
) -> np.ndarray:
    """Interpolate a base-10 DES ``logPkRatio_*.dat`` table onto ``(z_out, k_out)``."""
    with path.open() as fh:
        cols = fh.readline().strip().split()[1:]
    # Columns are in descending redshift order (e.g. z300 ... z000).
    cols_rev = list(reversed(cols))
    z_tab = np.array(
        [
            int(re.findall(r"\d+", c)[0]) / 10.0 ** (len(re.findall(r"\d+", c)[0]) - 1)
            for c in cols_rev
        ],
        dtype=float,
    )
    arr = np.loadtxt(path, skiprows=1)
    log10_k_tab = arr[:, 0]
    # Reverse redshift columns to ascending z order: shape (n_z, n_k).
    log10_s_tab = arr[:, 1:][:, ::-1].T
    interp = RegularGridInterpolator((z_tab, log10_k_tab), log10_s_tab)
    zz, kk = np.meshgrid(
        np.clip(z_out, z_tab[0], z_tab[-1]),
        np.clip(np.log10(k_out), log10_k_tab[0], log10_k_tab[-1]),
        indexing="ij",
    )
    s = 10.0 ** interp((zz, kk))
    s[:, k_out < 10.0 ** log10_k_tab[0]] = 1.0
    return s


def _build_schneider26(z_out: np.ndarray, k_out: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate Schneider et al. (2026, arXiv:2612.22829) redshift-growing models
    via ``BCemu2025``."""
    import BCemu

    emu = BCemu.BCemu2025()
    fb = 0.0493 / 0.315
    # Stellar parameters matched inside BCemu2025's training range (Sec. 3.4 of
    # arXiv:2612.22829) so k = 0.25-8 h/Mpc matches Fig. PS_zevol.png.
    star = dict(Theta_co=0.15, eta=0.20, deta=0.15, Nstar=0.028, fb=fb)
    specs = {
        "schneider26_ksz": lambda z: (
            star
            | dict(
                log10Mc=13.16 + 0.76 * min(z, 1.01),
                mu=0.63 + 0.26 * min(z, 1.01),
                delta=4.14 + 0.07 * min(z, 1.01),
            )
        ),
        "schneider26_xray": lambda z: (
            star
            | dict(
                log10Mc=13.69 + 0.06 * min(z, 0.70),
                mu=0.36 + 0.09 * min(z, 0.70),
                delta=4.68 - 0.05 * min(z, 0.70),
            )
        ),
        "schneider26_const_bfc": lambda z: (
            star | dict(log10Mc=13.65, mu=0.65, delta=4.40)
        ),
    }
    out = {}
    for name, fn in specs.items():
        rows = []
        for zv in z_out:
            k_emu, s_emu = emu.get_boost(fn(float(zv)), float(min(zv, emu.z_grid[-1])))
            row = np.interp(
                np.log(k_out),
                np.log(k_emu),
                s_emu,
                left=1.0,
                right=float(s_emu[-1]),
            )
            rows.append(row)
        out[name] = np.array(rows, dtype=float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--des-tables", type=Path, default=DEFAULT_DES_TABLES_DIR)
    a = ap.parse_args()

    k = np.geomspace(0.03, 30.0, 90)
    z = np.linspace(0.0, 3.0, 25)
    tables: dict[str, np.ndarray] = {}

    emulator = FlamingoBaryonResponseEmulator()
    for name, (gas, star, jet) in FLAMINGO_MODELS.items():
        tables[name] = np.array(
            [emulator.predict(k, float(zv), gas, star, jet) for zv in z], dtype=float
        )

    for name, fname in DES_HYDRO_TABLES.items():
        path = a.des_tables / fname
        if not path.is_file():
            raise FileNotFoundError(f"missing DES hydro table: {path}")
        tables[name] = _load_des_log10_table(path, z, k)

    tables.update(_build_schneider26(z, k))

    np.savez(a.out, k=k, z=z, model_names=np.array(list(tables)), **tables)
    print(f"Wrote {a.out} with {len(tables)} models on shape ({len(z)}, {len(k)}):")
    for name, arr in tables.items():
        vals_z0 = [
            round(float(np.interp(kv, k, arr[0])), 4) for kv in (0.5, 1.0, 2.0, 4.0)
        ]
        i_z05 = int(np.argmin(np.abs(z - 0.5)))
        i_z10 = int(np.argmin(np.abs(z - 1.0)))
        v05 = float(np.interp(2.0, k, arr[i_z05]))
        v10 = float(np.interp(2.0, k, arr[i_z10]))
        print(
            f"  {name:26s} z=0 k=[0.5,1,2,4]: {vals_z0} | k=2 z=[0,0.5,1]: [{vals_z0[2]:.4f}, {v05:.4f}, {v10:.4f}]"
        )


if __name__ == "__main__":
    main()
