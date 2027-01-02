"""Load committed tomographic n(z) tables (data/nz/*.json).

Pure stdlib: returns plain Python lists so this module is importable without
numpy. The forecaster interpolates these onto its own redshift grid.

Table schema (see scripts/build_nz.py):
  {kind, label, provenance, n_eff_total_arcmin2, [sigma_e_total],
   z:[...], bins:[{name, nz:[unit-area], frac, mean_z,
                   source: sigma_e, mean_z_prior_sigma,
                   lens:   bias, dz_prior_sigma}]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class NzBin:
    name: str
    nz: list[float]
    frac: float
    mean_z: float
    # source-only
    sigma_e: float | None = None
    mean_z_prior_sigma: float | None = None
    # lens-only
    bias: float | None = None
    dz_prior_sigma: float | None = None


@dataclass
class NzTable:
    kind: str
    label: str
    provenance: str
    n_eff_total_arcmin2: float
    z: list[float]
    bins: list[NzBin]
    sigma_e_total: float | None = None

    @property
    def n_bins(self) -> int:
        return len(self.bins)


def load_nz(path: str | Path) -> NzTable:
    raw = json.loads(Path(path).read_text())
    bins = [
        NzBin(
            name=b["name"],
            nz=b["nz"],
            frac=b["frac"],
            mean_z=b["mean_z"],
            sigma_e=b.get("sigma_e"),
            mean_z_prior_sigma=b.get("mean_z_prior_sigma"),
            bias=b.get("bias"),
            dz_prior_sigma=b.get("dz_prior_sigma"),
        )
        for b in raw["bins"]
    ]
    table = NzTable(
        kind=raw["kind"],
        label=raw["label"],
        provenance=raw.get("provenance", ""),
        n_eff_total_arcmin2=raw["n_eff_total_arcmin2"],
        z=raw["z"],
        bins=bins,
        sigma_e_total=raw.get("sigma_e_total"),
    )
    _validate(table, path)
    return table


def _validate(t: NzTable, path: str | Path) -> None:
    n = len(t.z)
    for b in t.bins:
        if len(b.nz) != n:
            raise ValueError(
                f"{path}: bin {b.name} nz length {len(b.nz)} != z grid {n}"
            )
    if t.kind == "source":
        for b in t.bins:
            if b.sigma_e is None:
                raise ValueError(f"{path}: source bin {b.name} missing sigma_e")
    elif t.kind == "lens":
        for b in t.bins:
            if b.bias is None:
                raise ValueError(f"{path}: lens bin {b.name} missing bias")
    else:
        raise ValueError(f"{path}: unknown kind {t.kind!r}")


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        t = load_nz(p)
        print(
            f"{t.kind:6s} {Path(p).name}: {t.n_bins} bins, n_eff={t.n_eff_total_arcmin2} "
            f"sigma_e={t.sigma_e_total}, grid {len(t.z)} pts [{t.z[0]}, {t.z[-1]}]"
        )
        for b in t.bins:
            extra = f"bias={b.bias}" if t.kind == "lens" else f"sigma_e={b.sigma_e}"
            print(f"   {b.name:9s} mean_z={b.mean_z:.3f} frac={b.frac:.3f} {extra}")
