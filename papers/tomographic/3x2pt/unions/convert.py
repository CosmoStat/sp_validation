"""The UNIONS release and the LSx lenses as the catalogues of the 3x2pt pipeline.

    python convert.py --galaxies G --lsx L --blind NAME --out O

``G`` is the release's tomographic sample with calibrated shears, as
``python -m sp_validation.mocks.threextwopt sources RECIPE --catalogue RELEASE``
writes it, and ``L`` the LSx sample's ``lens.npz``. ``O`` receives ``sources.npz``,
which declares the blind it must be measured under, and ``lenses.npz``, whose bin i
holds the redshift shells 2i and 2i + 1 (0.1 wide in ``z_est``, from 0.05).
"""

import argparse
from pathlib import Path

import numpy as np

from sp_validation import blinding


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--galaxies", required=True)
    ap.add_argument("--lsx", required=True)
    ap.add_argument("--blind", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if blinding.name_of(a.blind) == "none":
        raise SystemExit("UNIONS shears are measured under a blind: name it")
    a.out.mkdir(parents=True, exist_ok=True)
    with np.load(a.galaxies) as d:
        np.savez(a.out / "sources.npz", **dict(d, blind=blinding.name_of(a.blind)))
    with np.load(a.lsx) as d:
        lenses = {k: d[k] for k in ("ra", "dec", "w")}
        lenses["bin"] = d["shell"] // 2
    np.savez(a.out / "lenses.npz", **lenses)
    print("lenses per bin", np.bincount(lenses["bin"]).tolist())


if __name__ == "__main__":
    main()
