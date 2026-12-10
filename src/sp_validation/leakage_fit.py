"""PSF-leakage fit of the τ statistics by their templates.

    python -m sp_validation.leakage_fit INPUTS.npz --method lsq --out fit.json

Each sample ``<s>`` (a tomographic bin, the full sample) is fitted on its
data vector ``τ = X θ`` (ξ+ of τ_0, τ_2 and τ_5, concatenated) with
parameters θ such as α, β, η and the constants c1, c2. ``INPUTS`` holds, per
sample:

- ``<s>__tau`` (ndata,): the τ data vector;
- ``<s>__design`` (ndata, nparam): one template column per parameter;
- ``<s>__params`` (nparam,): the parameter names;
- ``<s>__v0`` (ndata, ndata) and ``<s>__w`` (k, k, ndata, ndata): the terms of
  the residual covariance ``V(θ) = V0 + Σ θ_b θ_b' W[b, b']``
  (``shear_psf_leakage.rho_tau_cov.CovTauTh.residual_cov_terms``). ``V0`` is
  the τ covariance of galaxies uncorrelated with the PSF, ``W`` the noise of
  the first k templates, which are star-star ρ statistics.

Methods:

- ``lsq``: least squares with the residual covariance ``V(θ)``, which carries
  the noise of the ρ templates as well as that of τ;
- ``gls``: least squares with the templates held fixed, ``V = V0``.

The output JSON gives, per sample, each parameter and its error
(``<name>`` and ``sigma_<name>``), the parameter covariance, the χ² at the
minimum, the degrees of freedom and the probability to exceed.
"""

import argparse
import json

import numpy as np
from scipy import stats
from shear_psf_leakage.rho_tau_cov import fit_leakage

METHODS = ("lsq", "gls")


def fit(tau, design, v0, w, method="lsq"):
    """Fit one sample; ``w`` is ignored by ``gls``."""
    f = fit_leakage(design, tau, v0, w if method == "lsq" else None)
    f["pte"] = float(stats.chi2.sf(f["chi2"], f["dof"]))
    return f


def fit_inputs(inputs, method="lsq"):
    """Fit every sample of ``inputs`` (a mapping in the INPUTS layout)."""
    out = {}
    for key in sorted(k for k in inputs if k.endswith("__tau")):
        s = key[: -len("__tau")]
        names = [str(n) for n in inputs[f"{s}__params"]]
        f = fit(
            inputs[key],
            inputs[f"{s}__design"],
            inputs[f"{s}__v0"],
            inputs[f"{s}__w"],
            method,
        )
        rec = {}
        for name, value, sigma in zip(names, f["theta"], f["sigma"], strict=True):
            rec[name] = float(value)
            rec[f"sigma_{name}"] = float(sigma)
        rec.update(
            chi2=f["chi2"],
            dof=int(f["dof"]),
            pte=f["pte"],
            params=names,
            cov=f["cov"].tolist(),
        )
        out[s] = rec
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", help="npz of per-sample tau, design, params, v0, w")
    p.add_argument("--method", choices=METHODS, default="lsq")
    p.add_argument("--out", required=True, help="output JSON")
    a = p.parse_args(argv)
    with np.load(a.inputs) as inputs:
        samples = fit_inputs(inputs, a.method)
    with open(a.out, "w") as f:
        json.dump({"method": a.method, "samples": samples}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
