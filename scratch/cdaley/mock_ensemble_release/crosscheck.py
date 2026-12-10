"""Seed 1 through cosmo_val itself, against mock.py's vector.

mock.py calls cosmo_val's estimators on arrays in memory; here the catalogue it
wrote is measured by CosmologyValidation as any catalogue is, and the fine-grid
part goes through the workflow's COSEBIs and pure-E/B functions by pack.py.
"""

import os

import numpy as np
import yaml
from settings import CV, GRIDS, PAIRS, RELEASE, REPO, ROOT

from sp_validation import sacc_io
from sp_validation.cosmo_val import CosmologyValidation

out = ROOT / "crosscheck"
entries = yaml.safe_load((REPO / "cosmo_val/cat_config.yaml").read_text())
entry = entries["SP_v2.0.0"]
entry.update(
    blind="none",
    subdir=str(out),
    mask=str(RELEASE / "masks/footprint-nside4096-ring.fits"),
    cov_th={"survey": str(RELEASE / "catalogs/survey.json")},
)
entry["shear"].update(
    path="mock_00001.h5",
    R=1.0,
    w_col="w_des",
    redshift_path=str(RELEASE / "nz/nz_tomo.txt"),
)
for kind in ("psf", "star"):
    entry[kind]["path"] = str(out / "mock_00001.h5")
config = {
    "MOCK": entry,
    "nz": {"subdir": str(RELEASE / "nz"), "dndz": {"path": "nz_tomo.txt"}},
    "paths": {"output": str(out)},
}
(out / "cat_config.yaml").write_text(yaml.safe_dump(config))
os.chdir(out)
keys = ("nside", "binning", "power", "n_ell_bins", "ell_step", "pol_factor", "b_target")
cv = CosmologyValidation(
    versions=["MOCK"],
    catalog_config=str(out / "cat_config.yaml"),
    output_dir=str(out),
    npatch=1,
    cell_method="catalog",
    **{k: CV[k] for k in keys},
)
mine = np.load(ROOT / "vectors/00001.npz")


def compare(name, a, b):
    worst = np.max(np.abs(np.asarray(a) - b)) / np.sqrt(np.mean(np.square(b)))
    print(f"{name}: max |difference| / rms = {worst:.1e}", flush=True)


cv.calculate_pseudo_cl(compute_tomography=True, out_path=str(out / "pseudo_cl.sacc"))
part = sacc_io.load(out / "pseudo_cl.sacc")
for k, (a, b) in enumerate(PAIRS):
    for row, dtype in ((0, sacc_io.CL_EE), (1, sacc_io.CL_EB), (3, sacc_io.CL_BB)):
        value = part.get_mean(dtype, (f"source_{a - 1}", f"source_{b - 1}"))
        compare(f"{dtype} {a}{b}", value, mine["cl"][k, row])
for grid, (low, high, nbins) in GRIDS.items():
    ggs = cv.calculate_2pcf_version(
        "MOCK",
        npatch=1,
        compute_tomography=True,
        grid=grid,
        min_sep=low,
        max_sep=high,
        nbins=nbins,
    )
    for k, (a, b) in enumerate(PAIRS):
        gg = ggs[f"tomo_bin_{a}_tomo_bin_{b}"]
        for key in ("xip", "xim", "weight"):
            compare(f"{grid} {key} {a}{b}", getattr(gg, key), mine[f"{grid}_{key}"][k])
