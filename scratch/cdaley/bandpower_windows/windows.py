"""Bandpower windows of the v2.0.0 galaxies, from workspace and from catalogue.

Reads the release-matched mock ensemble's geometry: per tomographic bin the
release positions and weights, per bin pair the release's NaMaster workspace.
Also pushes the mocks' input C_ell^EE through NaMaster's own coupling matrix to
l = 8191, for a check of the windows and for the B modes it leaves. Writes
windows.npz.
"""

import time

import numpy as np
import pymaster as nmt
from settings import BINS, MOCKS, OUT, PAIRS

from sp_validation.pseudo_cl import (
    bandpower_window_from_catalog,
    bandpower_window_from_workspace,
)

catalogs = {}
for b in BINS:
    cat = np.load(MOCKS / f"geometry/bin{b}.npy", mmap_mode="r")
    catalogs[b] = tuple(np.array(cat[c]) for c in ("ra", "dec", "w"))
workspaces = {
    (a, b): nmt.NmtWorkspace.from_file(str(MOCKS / f"geometry/workspace_{a}_{b}.fits"))
    for a, b in PAIRS
}

old, new = [], []
for a, b in PAIRS:
    start = time.perf_counter()
    other = catalogs[b] if b != a else None
    new.append(bandpower_window_from_catalog(workspaces[a, b], catalogs[a], other)[1])
    print(f"window {a} {b}: {time.perf_counter() - start:.0f} s", flush=True)
    old.append(bandpower_window_from_workspace(workspaces[a, b])[1])

spectra = np.load(OUT / "mock_theory.npz")["cl_ee"]
n, lmax = old[0].shape[0], new[0].shape[0] - 1
fields = {
    b: nmt.NmtFieldCatalog(
        [ra, dec], w, None, lmax=lmax, lmax_mask=2 * lmax, spin=2, lonlat=True
    )
    for b, (ra, dec, w) in catalogs.items()
}
bins = nmt.NmtBin.from_lmax_linear(lmax, 50)
coupled = []
for p, (a, b) in enumerate(PAIRS):
    wide = nmt.NmtWorkspace.from_fields(fields[a], fields[b], bins)
    cl = np.zeros((4, lmax + 1))
    cl[0] = spectra[a - 1, b - 1][: lmax + 1]
    coupled.append(workspaces[a, b].decouple_cell(wide.couple_cell(cl)[:, :n]))
    ratio = new[p].T @ cl[0] / coupled[p][0] - 1
    print(
        f"window / NaMaster coupling - 1, {a} {b}: {np.abs(ratio).max():.1e}",
        flush=True,
    )
    del wide
np.savez(OUT / "windows.npz", old=old, new=new, coupled=coupled)
