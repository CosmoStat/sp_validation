"""Collect the ensemble into one template SACC and means_<N>.npz.

Every mock shares the release's positions and weights, so COSEBIs and pure E/B
are one matrix per bin pair applied to each mock's fine-grid ξ±. The template is
the release SACC without its PSF statistics: same rows, n(z), bandpower windows
and covariance, holding the first mock's data vector.
"""

import json

import numpy as np
import sacc
from settings import CV, GRIDS, PAIRS, RELEASE, ROOT

from sp_validation.b_modes import (
    cosebis_operator,
    log_bin_edges,
    pure_eb_operator,
)

paths = sorted((ROOT / "vectors").glob("[0-9]*.npz"))
names = [p.stem for p in paths]
mocks = [np.load(p) for p in paths]


def stack(key):
    """(nmock, npair, ...) array of one product."""
    return np.array([m[key] for m in mocks])


fine = np.concatenate([stack("integration_xip"), stack("integration_xim")], axis=2)
theta, weight = mocks[0]["integration_meanr"], mocks[0]["integration_weight"]
assert all(np.allclose(m["integration_weight"], weight, rtol=1e-9) for m in mocks)
edges = log_bin_edges(*GRIDS["integration"])
fine_edges = np.geomspace(*GRIDS["integration"][:2], GRIDS["integration"][2] + 1)
low, high, n_report = GRIDS["reporting"]
report_edges = np.geomspace(low, high, n_report + 1)

path = ROOT / "geometry/operators.npz"
if not path.exists():
    cut = tuple(CV["fiducial_scale_cut"])
    nmodes = CV["cosebis"]["nmodes"]
    np.savez(
        path,
        cosebis=[cosebis_operator(t, *edges, cut, nmodes) for t in theta],
        pure_eb=[pure_eb_operator(w, fine_edges, report_edges)[0] for w in weight],
        binning=[pure_eb_operator(w, fine_edges, report_edges)[1] for w in weight],
    )
operators = np.load(path)
cosebis = np.einsum("pij,mpj->mpi", operators["cosebis"], fine)
pure = np.einsum("pij,mpj->mpi", operators["pure_eb"], fine)
cl = stack("cl")  # (mock, pair, [EE, EB, BE, BB], band)
nmodes = cosebis.shape[2] // 2
products = {
    "galaxy_shear_xi_plus": stack("reporting_xip"),
    "galaxy_shear_xi_minus": stack("reporting_xim"),
    "galaxy_shear_cl_ee": cl[:, :, 0],
    "galaxy_shear_cl_eb": cl[:, :, 1],
    "galaxy_shear_cl_bb": cl[:, :, 3],
    "galaxy_shear_cosebi_ee": cosebis[:, :, :nmodes],
    "galaxy_shear_cosebi_bb": cosebis[:, :, nmodes:],
}
for i, mode in enumerate(["E", "B", "Amb"]):
    for j, sign in enumerate(["plus", "minus"]):
        block = slice((2 * i + j) * n_report, (2 * i + j + 1) * n_report)
        products[f"galaxy_shear_xiPure{mode}_{sign}"] = pure[:, :, block]

template = sacc.Sacc.load_fits(str(RELEASE / "data_vector/SP_v2.0_tomo.sacc"))
template.keep_indices(
    [i for i, d in enumerate(template.data) if d.data_type in products]
)
template.remove_tracers([t for t in template.tracers if t.startswith("psf")])
# The PSF block is left empty, and FITS cannot hold a zero-size table.
template.add_covariance([c for c in template.covariance.blocks if len(c)], True)
mean = np.full((len(mocks), len(template.data)), np.nan)
geometry = {}
for dtype, values in products.items():
    for p, (a, b) in enumerate(PAIRS):
        tracers = (f"source_{a - 1}", f"source_{b - 1}")
        rows = template.indices(dtype, tracers)
        assert len(rows) == values.shape[2], (dtype, tracers, len(rows))
        mean[:, rows] = values[:, p]
        if dtype == "galaxy_shear_xi_plus":
            for tag, key in (("theta", "meanr"), ("npairs",) * 2, ("weight",) * 2):
                release = np.array([template.data[i].tags[tag] for i in rows])
                ratio = mocks[0][f"reporting_{key}"][p] / release - 1
                geometry.setdefault(key, []).append(np.abs(ratio).max())
        if dtype == "galaxy_shear_cosebi_ee":
            tags = template.data[rows[0]].tags
            assert (tags["theta_min"], tags["theta_max"]) == tuple(
                CV["fiducial_scale_cut"]
            ), tags
assert np.isfinite(mean).all()
print(
    "max |mock/release - 1| of the xi pair geometry:",
    {k: f"{max(v):.1e}" for k, v in geometry.items()},
)

for i, value in enumerate(mean[0]):
    template.data[i].value = float(value)
template.metadata.update(catalogue_version=f"RELEASE_MOCK_{names[0]}", npatch=1)
template.metadata["blind"] = "none"
out = ROOT / "pack"
out.mkdir(exist_ok=True)
template.save_fits(str(out / f"RELEASE_MOCK_{names[0]}_tomo.sacc"), overwrite=True)
np.savez_compressed(out / f"means_{len(mocks)}.npz", mean=mean, name=names)
(out / "geometry_check.json").write_text(
    json.dumps({k: [float(x) for x in v] for k, v in geometry.items()}, indent=1)
)
print(f"packed {len(mocks)} mocks x {mean.shape[1]} rows")
