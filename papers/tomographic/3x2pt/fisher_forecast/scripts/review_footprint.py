"""LSx imaging footprint inside the public DES round-19 polygon (github.com/kadrlica/skymap des-round19-poly.txt as des.txt,
spherex-allsky docs/paper/figures/footprints/data.npz as fp.npz). Run with: uv run --no-project --with healpy --with numpy --with matplotlib python."""

import healpy as hp
import numpy as np
from matplotlib.path import Path

L = [
    line.split()
    for line in open("des.txt")
    if line.strip() and not line.startswith("#")
]
v = np.array([[float(a) for a in row[:2]] for row in L])
v = v[np.isfinite(v).all(1)]
ra = np.where(v[:, 0] > 180, v[:, 0] - 360, v[:, 0])
print(len(v), ra.min(), ra.max(), v[:, 1].min(), v[:, 1].max())
d = np.load("fp.npz")
ns = int(d["nside"])
reg = d["region"]
th, ph = hp.pix2ang(ns, np.arange(len(reg)))
r = np.degrees(ph)
r = np.where(r > 180, r - 360, r)
dec = 90 - np.degrees(th)
ins = Path(np.c_[ra, v[:, 1]]).contains_points(np.c_[r, dec])
A = hp.nside2pixarea(ns, degrees=True)
print("nside", ns, "DES polygon area", ins.sum() * A)
for k, n in {1: "dr9n", 2: "dr10s", 3: "delve", 4: "dr11d"}.items():
    print(n, (ins & (reg == k)).sum() * A)
print(
    "any LSx", (ins & (reg > 0)).sum() * A, "frac", (ins & (reg > 0)).sum() / ins.sum()
)
b = np.sin
