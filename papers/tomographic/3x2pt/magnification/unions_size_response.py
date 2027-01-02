#!/usr/bin/env python
"""Magnification count response c = d ln N / d kappa of UNIONS v2.0.0 calibrated sources, per tomographic bin, all and blue
(BPZ T_B > 1.7), and of the two halves of a size split at sigma = 2.10 h^-1 kpc (LSx R_e = 4.6 kpc, the blue-disc crossing).

Selection boundaries that move under magnification (calibrated-sample README, bound-9 config): metacal 10 < S/N < 500 and
0.707 < T / T_PSF < 9. Tomographic bins come from BPZ colours (achromatic: unmoved). Under mu = 1 + 2 kappa, T -> mu T
(d ln T / d kappa = 2), sigma = sqrt(T/2) D_A -> d ln sigma / d kappa = 1, and the Gaussian matched-filter S/N ~ F / sqrt(T + T_PSF)
moves by d ln S/N / d kappa = 2 - r / (1 + r), r = T / T_PSF. So
    c = -2 + (density just above S/N 10 x rate) - (just below 500) + 2 (just above r 0.707) - 2 (just below 9) + c_split,
each boundary density one-sided over the members of the subset itself (a galaxy entering from below takes the properties of
those just inside), c_split by moving sigma by 1 +- kappa. Weighted (w_des, the shear weight) and unweighted. The response of the
weights themselves (w depends on S/N and size) is not included. Input: the 3,000,000-row random sample of the calibrated sources
made by the ia-size-cancellation dream (/scratch/cmurray/ia_size_cancel/sample.npz).

    python unions_size_response.py SAMPLE.npz OUT.json
"""

import json
import sys

import numpy as np

SPLIT = 2.10
KAP = 0.01
DL = 0.05


def resp(d, sel, w):
    W = w[sel].sum()
    lsn, lr = np.log(d["snr"]), np.log(d["ratio"])
    rate = 2 - d["ratio"] / (1 + d["ratio"])
    band = lambda x, a, b: sel & (x > a) & (x <= b)  # noqa: E731
    out = dict(n=int(sel.sum()), c_area=-2.0)
    out["c_snr_lo"] = float(
        (w * rate)[band(lsn, np.log(10), np.log(10) + DL)].sum() / W / DL
    )
    out["c_snr_hi"] = float(
        -(w * rate)[band(lsn, np.log(500) - DL, np.log(500))].sum() / W / DL
    )
    out["c_size_lo"] = float(
        2 * w[band(lr, np.log(0.707), np.log(0.707) + DL)].sum() / W / DL
    )
    out["c_size_hi"] = float(-2 * w[band(lr, np.log(9) - DL, np.log(9))].sum() / W / DL)
    return out


def main(path, out):
    d = dict(np.load(path))
    res = dict(method=__doc__.split("\n\n")[0], split_sigma=SPLIT, bins={})
    for b in (1, 2, 3, 4):
        for col in ("all", "blue"):
            base = (d["tom"] == b) & ((d["tb"] > 1.7) if col == "blue" else True)
            for wt in ("w", "n"):
                w = d["w"].astype(float) if wt == "w" else np.ones(len(d["w"]))
                for half in ("all", "small", "large"):
                    s = d["sig"].astype(float)
                    if half == "all":
                        sel, sp, sm = base, base, base
                    elif half == "small":
                        sel, sp, sm = (
                            base & (s < SPLIT),
                            base & (s * (1 + KAP) < SPLIT),
                            base & (s * (1 - KAP) < SPLIT),
                        )
                    else:
                        sel, sp, sm = (
                            base & (s >= SPLIT),
                            base & (s * (1 + KAP) >= SPLIT),
                            base & (s * (1 - KAP) >= SPLIT),
                        )
                    r = resp(d, sel, w)
                    r["c_split"] = float(
                        (w[sp].sum() - w[sm].sum()) / (2 * KAP * w[sel].sum())
                    )
                    r["share"] = float(w[sel].sum() / w[base].sum())
                    r["c"] = float(sum(v for k, v in r.items() if k.startswith("c_")))
                    res["bins"].setdefault(str(b), {}).setdefault(col, {}).setdefault(
                        wt, {}
                    )[half] = r
            for half in ("all", "small", "large"):
                r = res["bins"][str(b)][col]["w"][half]
                print(
                    f"bin {b} {col:4s} {half:5s} share {r['share']:.2f}  c = {r['c']:+.2f}  (S/N {r['c_snr_lo']:+.2f} {r['c_snr_hi']:+.2f}, "
                    f"size floor {r['c_size_lo']:+.2f} {r['c_size_hi']:+.2f}, split {r['c_split']:+.2f})  unweighted {res['bins'][str(b)][col]['n'][half]['c']:+.2f}"
                )
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
