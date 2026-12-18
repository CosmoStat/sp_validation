"""What every mock shares with the release: positions, weights and |e| per bin.

Reads the calibrated release catalogue and, for each tomographic bin, applies
the bin's own response and additive bias as the release data vector does. Only
the modulus of the calibrated ellipticity is kept, so no real shear goes past
this script. Also writes the pseudo-Cl workspaces, which depend on positions
and weights alone, and compares the samples with survey_tomo.json.
"""

import json
import os

import numpy as np
import pymaster as nmt
from settings import BINS, PAIRS, RELEASE, ROOT, namaster_bins, namaster_field

from sp_validation.io import Catalogue
from sp_validation.response import calibrated_shear, sample_response

out = ROOT / "geometry"
out.mkdir(parents=True, exist_ok=True)
with Catalogue(RELEASE / "catalogs/calibrated") as catalogue:
    record = catalogue.record
    rows = catalogue.whole
    col = {
        name: np.asarray(rows[name])
        for name in ("TOM_BIN_ID", "RA", "Dec", "w_des", "e1", "e2")
    }
survey = json.loads((RELEASE / "catalogs/survey_tomo.json").read_text())
area = survey["area_deg2"] * 3600
dtype = [("ra", "f8"), ("dec", "f8"), ("w", "f8"), ("abs_e", "f8")]
summary, fields = {}, {}
for b in BINS:
    sel = col["TOM_BIN_ID"] == b
    cat = np.empty(np.count_nonzero(sel), dtype)
    cat["ra"], cat["dec"], cat["w"] = col["RA"][sel], col["Dec"][sel], col["w_des"][sel]
    e = np.array([col["e1"][sel], col["e2"][sel]], float)
    g = calibrated_shear(
        e, cat["w"], sample_response(record, "TOM_BIN_ID", b), np.array(record["R"])
    )
    cat["abs_e"] = np.hypot(*g)
    np.save(out / f"bin{b}.npy", cat)
    w, w2 = cat["w"].sum(), (cat["w"] ** 2).sum()

    def sigma_e(shear):
        return float(np.sqrt(np.sum(cat["w"] ** 2 * np.sum(shear**2, 0)) / (2 * w2)))

    reference = survey["samples"][f"bin{b}"]
    summary[b] = dict(
        n=len(cat),
        sum_w=w,
        sum_w2=w2,
        n_eff=w**2 / w2 / area,
        sigma_e=sigma_e(g),
        sigma_e_whole_sample_response=sigma_e(e),
        abs_e_above_1=float(np.mean(cat["abs_e"] > 1)),
        release={k: reference[k] for k in ("sum_w", "sum_w2", "n_eff", "sigma_e")},
    )
    print(b, json.dumps(summary[b], indent=1), flush=True)
    fields[b] = namaster_field(cat, *g)
(out / "summary.json").write_text(json.dumps(summary, indent=1))

binning = namaster_bins()
for a, b in PAIRS:
    path = out / f"workspace_{a}_{b}.fits"
    if path.exists():
        os.remove(path)
    nmt.NmtWorkspace.from_fields(fields[a], fields[b], binning).write_to(str(path))
    print("workspace", a, b, flush=True)
