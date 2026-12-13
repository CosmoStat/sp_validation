#!/usr/bin/env python
"""k_t for lsx_type_response.py: how the fractional chi2 gain of an extended model over PSF, X = (chi2_ext - chi2_psf) / chi2_psf, grows with size
at the legacypipe threshold X = 0.01. Magnification scales size by mu^(1/2) = 1 + kappa, so k_t = d ln X / d ln r_e there.

Noiseless: a round exponential (and de Vaucouleurs) galaxy of half-light radius r_e, rendered by the Tractor through the PSF, fitted by the Tractor
with a PointSource (position, flux) and a RexGalaxy (position, flux, r_e). chi2_<model> = sum(img^2 iv) - sum((img - model)^2 iv), the improvement
over no source, as DCHISQ is. X does not depend on S/N without noise. PSFs: circular Gaussians of FWHM 1.1, 1.3 and 1.6 arcsec on 0.262" pixels
(DECam; MzLS is 0.262" too). Runs inside legacypipe:DR10.0.1 (the Tractor of the production run).

    python type_xslope.py OUT.json
"""

import json
import sys

import numpy as np
from legacypipe.survey import LogRadius, RexGalaxy
from tractor import (
    ConstantSky,
    Flux,
    Image,
    LinearPhotoCal,
    NullWCS,
    PixPos,
    PointSource,
    Tractor,
)
from tractor.ellipses import EllipseE
from tractor.galaxy import DevGalaxy, ExpGalaxy
from tractor.psf import NCircularGaussianPSF

PIX = 0.262
N = 63


def fit_chi2(img, iv, psf, src):
    tim = Image(
        data=img,
        inverr=np.sqrt(iv),
        psf=psf,
        wcs=NullWCS(pixscale=PIX),
        photocal=LinearPhotoCal(1.0),
        sky=ConstantSky(0.0),
    )
    tim.freezeAllBut()
    tr = Tractor([tim], [src])
    tr.freezeParam("images")
    for _ in range(200):
        dlnp, _, _ = tr.optimize(shared_params=False)
        if dlnp < 1e-6:
            break
    mod = tr.getModelImage(0)
    return float((img**2 * iv).sum() - ((img - mod) ** 2 * iv).sum())


def X_of(re, fwhm, prof):
    psf = NCircularGaussianPSF([fwhm / 2.35 / PIX], [1.0])
    c = N // 2
    G = (ExpGalaxy if prof == "exp" else DevGalaxy)(
        PixPos(c + 0.17, c - 0.21), Flux(1000.0), EllipseE(re, 0.0, 0.0)
    )
    blank = Image(
        data=np.zeros((N, N), np.float32),
        inverr=np.ones((N, N), np.float32),
        psf=psf,
        wcs=NullWCS(pixscale=PIX),
        photocal=LinearPhotoCal(1.0),
        sky=ConstantSky(0.0),
    )
    img = Tractor([blank], [G]).getModelImage(0).astype(np.float64)
    iv = np.full_like(img, 1.0)
    d_psf = fit_chi2(img, iv, psf, PointSource(PixPos(c, c), Flux(900.0)))
    d_rex = fit_chi2(
        img,
        iv,
        psf,
        RexGalaxy(PixPos(c, c), Flux(900.0), LogRadius(np.log(max(re, 0.05)))),
    )
    return (d_rex - d_psf) / d_psf


def main(out):
    res = dict(method=__doc__.split("\n\n")[0], runs=[])
    kts = []
    for prof in ("exp", "dev"):
        for fwhm in (1.1, 1.3, 1.6):
            re = np.geomspace(0.05, 1.5, 30)
            X = np.array([X_of(r, fwhm, prof) for r in re])
            lnX, lnr = np.log(np.clip(X, 1e-12, None)), np.log(re)
            slope = np.gradient(lnX, lnr)
            ok = X > 0
            rstar = float(np.exp(np.interp(np.log(0.01), lnX[ok], lnr[ok])))
            kt = float(np.interp(np.log(rstar), lnr, slope))
            kts.append(kt)
            res["runs"].append(
                dict(
                    profile=prof,
                    fwhm=fwhm,
                    re=re.tolist(),
                    X=X.tolist(),
                    re_at_threshold=rstar,
                    k_t=kt,
                )
            )
            print(
                f'{prof} FWHM {fwhm}: X = 0.01 at r_e = {rstar:.3f}", k_t = {kt:.2f}',
                flush=True,
            )
    # The fiducial is exponential discs at the median seeing; the spread over profiles and seeing is the systematic
    fid = [r["k_t"] for r in res["runs"] if r["profile"] == "exp" and r["fwhm"] == 1.3][
        0
    ]
    res["k_t_at_threshold"] = fid
    res["k_t_range"] = [min(kts), max(kts)]
    res["gaussian_theory"] = (
        "X = t^2 / (4 (1 + t)), t = s^2 / sigma_psf^2: k_t = 2 (2 - t / (1 + t)) = 3.64 at X = 0.01"
    )
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
