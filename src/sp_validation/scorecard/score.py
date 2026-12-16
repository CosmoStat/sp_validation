"""Score a patch: the release and a stack's catalogue on the same tiles, side by side.

    python -m sp_validation.scorecard.score --old OLD --new NEW \
        --old-measured OLD.json --new-measured NEW.json --out scorecard.json

Both catalogue directories are :mod:`sp_validation.scorecard.catalogues`
products and both measurements :mod:`sp_validation.scorecard.measure` outputs.
To them the score adds each catalogue's record and response, and the paired
view: the galaxies present in both (same ``OBJECT_ID``), in which shape noise
cancels, ``Δe = e_new − e_old``, its response to the PSF, read through the
star-side terms, and the slope of new shapes on old. With ``--hscz``, the
r-versus-z leakage of both catalogues on the galaxies the HSC-z pilot
measured (:mod:`sp_validation.scorecard.hscz`). The scorecard is blind-safe.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import catalogues, hscz, measure


def raw_shear(gal, record, name):
    """Shapes of sample ``name`` calibrated without any additive term,
    ``R_s⁻¹ e_raw = R_s⁻¹ (R e + c_e)``, from a catalogue's ``e`` (which
    carries the whole sample's ``R`` and ``c_e``; ``R_s`` is the sample's own
    response)."""
    R = np.array(record["R"])
    c = np.array(record.get("c_e") or [0.0, 0.0])
    raw = R @ np.array([gal["e1"].to_numpy(float), gal["e2"].to_numpy(float)]) + c[:, None]
    Rs = (
        np.array(record["bins"]["records"][name[3:]]["R"])
        if name.startswith("bin")
        else R
    )
    return np.linalg.solve(Rs, raw)


def _tile_mean(x, w, tiles):
    """Weighted mean of (2, n) ``x`` and its delete-one-tile jackknife error."""
    _, g = np.unique(tiles, return_inverse=True)
    sums = np.stack([np.bincount(g, w * x[0]), np.bincount(g, w * x[1])], axis=1)
    return measure.jackknife((sums, np.bincount(g, w)))


def samples(gal):
    """(name, mask) of :data:`measure.SAMPLES`, and ``listed``, the galaxies
    with an epoch on a listed broken-PSF CCD (``ON_LISTED``) when any are."""
    tb = gal["TOM_BIN_ID"].to_numpy()
    out = [
        (n, np.ones(len(gal), bool) if n == "all" else tb == int(n[3:]))
        for n in measure.SAMPLES
    ]
    if "ON_LISTED" in gal and gal["ON_LISTED"].any():
        out.append(("listed", gal["ON_LISTED"].to_numpy(bool)))
    return out


def mean_shear(gal, record):
    """Each sample's mean shear before any additive correction, with tile
    jackknife errors."""
    out = {}
    for name, m in samples(gal):
        if not m.any():
            continue
        x = raw_shear(gal[m], record, name)
        mu, err = _tile_mean(x, gal["w"].to_numpy()[m], gal["TILE_KEY"].to_numpy()[m])
        out[name] = dict(mean=mu.tolist(), sigma=err.tolist())
    return out


def paired(old, new, rec_old, rec_new, threads=8, nrot=20, lmax=4096, stars=None):
    """Matched galaxies (same OBJECT_ID): counts, and per sample (``all`` on
    ``e``, ``binK`` on ``g`` of the galaxies v2.0.1 puts in bin K) the mean and
    rms of Δ = new − old and the one-point leakage slope of Δ on the PSF
    ellipticity (Δα: on the old model's PSF ellipticity at the galaxy; also
    on the new model's, and as the difference of each side's slope on its
    own model, so a smoother model's less attenuated slope shows; and on
    the old PSF per T/T_PSF class of the old catalogue), the shape slope (of new
    shapes on old: not a shear calibration, since it carries shape noise), and the additive difference Δc (the mean of Δ of
    shapes calibrated without additive terms, :func:`raw_shear`), with tile
    jackknife errors; and the B-mode difference :func:`delta_bmodes`, with
    paired pseudo-Cℓ from ``nrot`` joint rotations for all galaxies (none
    where the shapes are identical). Shape noise cancels in Δ. When ``new``
    is ``old`` less some galaxies (v2.0.1 against v2.0.0), ``removal_bb``
    is their contribution to Cℓ^BB (:func:`measure.removal_bb`). Given
    ``stars`` (``{"old": df, "new": df}``), the all-galaxy B modes carry the
    difference field's crosses with each side's star residuals
    (:func:`measure.diff_star_cross`)."""
    o = old.set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    removal = None
    if len(ids) == len(new) < len(old):
        # new is old less some galaxies: read it as their removal.
        e = np.array([old["e1"].to_numpy(float), old["e2"].to_numpy(float)])
        wo = old["w"].to_numpy(float)
        e -= np.average(e, axis=1, weights=wo)[:, None]
        removal = measure.removal_bb(
            old["RA"].to_numpy(float),
            old["Dec"].to_numpy(float),
            wo,
            e[0],
            e[1],
            {"old_only": ~old["OBJECT_ID"].isin(ids).to_numpy()},
            lmax,
            nrot,
        )
    o, n = o.loc[ids], n.loc[ids]
    tb_o, tb_n = o["TOM_BIN_ID"].to_numpy(), n["TOM_BIN_ID"].to_numpy()
    out = dict(
        n_old=int(len(old)),
        n_new=int(len(new)),
        n_matched=int(len(ids)),
        new_only=int(len(new) - len(ids)),
        old_only=int(len(old) - len(ids)),
        bin_agreement=float(np.mean(tb_o == tb_n)),
        removal_bb=removal,
        samples={},
    )
    w = np.sqrt(o["w"].to_numpy() * n["w"].to_numpy())
    if "R_DIAG" in o and "R_DIAG" in n:
        dR = n["R_DIAG"].to_numpy(float) - o["R_DIAG"].to_numpy(float)
        mu, sig = _tile_mean(np.array([dR, dR]), np.ones(len(dR)), o["TILE_KEY"].to_numpy())
        out["response"] = dict(
            mean_R_old=float(o["R_DIAG"].mean()),
            mean_R_new=float(n["R_DIAG"].mean()),
            delta_R=float(mu[0]),
            sigma_delta_R=float(sig[0]),
            fraction_abs_delta_R_gt_1=float(np.mean(np.abs(dR) > 1)),
        )
    for name, m in samples(o.reset_index()):
        c = ("g1", "g2") if name.startswith("bin") else ("e1", "e2")
        if not m.any():
            continue
        d = np.array(
            [
                n[c[0]].to_numpy()[m] - o[c[0]].to_numpy()[m],
                n[c[1]].to_numpy()[m] - o[c[1]].to_numpy()[m],
            ],
            float,
        )
        p = np.array([o["e1_PSF"].to_numpy()[m], o["e2_PSF"].to_numpy()[m]], float)
        pn = np.array([n["e1_PSF"].to_numpy()[m], n["e2_PSF"].to_numpy()[m]], float)
        wm = w[m]
        tiles = o["TILE_KEY"].to_numpy()[m]
        r = measure.one_point_alpha(d, p, wm, tiles)
        rn = measure.one_point_alpha(d, pn, wm, tiles)
        eo = np.array([o[c[0]].to_numpy()[m], o[c[1]].to_numpy()[m]], float)
        en = np.array([n[c[0]].to_numpy()[m], n[c[1]].to_numpy()[m]], float)
        own = measure.alpha_difference(en, pn, eo, p, wm, tiles)
        by_size = measure.alpha_by_size(d, p, wm, tiles, o["SIZE_RATIO"].to_numpy()[m])
        slope = measure.one_point_alpha(en, eo, wm, tiles)
        dc, sdc = _tile_mean(
            raw_shear(n[m], rec_new, name) - raw_shear(o[m], rec_old, name), wm, tiles
        )
        out["samples"][name] = dict(
            n=int(m.sum()),
            delta_c=dc.tolist(),
            sigma_delta_c=sdc.tolist(),
            bmodes=None
            if name == "listed" or not np.any(d)
            else delta_bmodes(
                o[m], n[m], c, wm, threads, nrot if name == "all" else 0,
                stars=stars if name == "all" else None,
            ),
            delta_alpha=r["alpha"],
            sigma_delta_alpha=r["sigma_alpha"],
            delta_alpha_new_psf=rn["alpha"],
            sigma_delta_alpha_new_psf=rn["sigma_alpha"],
            delta_alpha_own_psf=own["delta"],
            sigma_delta_alpha_own_psf=own["sigma"],
            delta_alpha_by_size=by_size,
            rms_d=float(math.sqrt(0.5 * np.average(d[0] ** 2 + d[1] ** 2, weights=wm))),
            corr_1=float(
                np.corrcoef(o[c[0]].to_numpy()[m], n[c[0]].to_numpy()[m])[0, 1]
            ),
            shape_slope=slope["alpha"],
            sigma_shape_slope=slope["sigma_alpha"],
        )
    return out


def delta_bmodes(o, n, cols, w, threads, nrot=20, lmax=4096, stars=None):
    """B modes of new minus old on matched galaxies: the same positions and
    weights carry each catalogue's shapes, ξ± of both share jackknife
    regions, and COSEBIs and pure-mode ξ_B of ``ξ_new − ξ_old`` take the
    jackknife covariance of that difference, in which the shared shape noise
    and sky cancel; the shear ratio new/old (:func:`measure.shear_ratio`);
    and the paired pseudo-Cℓ BB
    (:func:`measure.paired_pseudo_cl`) with ``nrot`` joint rotations, and
    given ``stars`` the field's star crosses (:func:`measure.diff_star_cross`)."""
    import treecorr

    ra, dec = o["RA"].to_numpy(float), o["Dec"].to_numpy(float)
    npatch = max(20, int(round(measure.occupied_area(ra, dec))))
    gg, e = [], []
    centres = None
    for cat in (n, o):
        x = np.array([cat[cols[0]].to_numpy(float), cat[cols[1]].to_numpy(float)])
        x -= np.average(x, axis=1, weights=w)[:, None]
        e.append(x)
        g = measure.fine_xi(ra, dec, w, x[0], x[1], npatch, threads, centres)
        centres = g.patch_centers
        gg.append(g)
    cov = treecorr.estimate_multi_cov(gg, "jackknife")
    k = 2 * len(gg[0].meanr)
    A = np.hstack([np.eye(k), -np.eye(k)])
    out = measure.config_bmodes(
        gg[0].meanr,
        gg[0].xip - gg[1].xip,
        gg[0].xim - gg[1].xim,
        gg[0].weight,
        A @ cov @ A.T,
        npatch,
    )
    del gg
    out["shear_ratio"] = measure.shear_ratio(ra, dec, w, e[0], e[1], threads, centres)
    if nrot:
        out["pseudo_cl"] = measure.paired_pseudo_cl(
            ra, dec, w, e[1], e[0], lmax, nrot
        )
        if stars:
            out["star_cross"] = measure.diff_star_cross(
                ra, dec, w, e[0] - e[1], stars, lmax, nrot
            )
    return out


# Mean metacal response of v2.0.1's whole sample over that of its galaxies above
# BRIGHT_SNR: a bright sample's shapes, calibrated with the whole sample's, times this.
BRIGHT_SCALE_OLD = 0.7869 / 0.8817


def bright(old, new, nrot=20):
    """:func:`measure.bin_pair_bb` of galaxies above ``measure.BRIGHT_SNR``, any
    tomographic bin or none: each catalogue on its own galaxies, and ``matched``
    on galaxies above it in both (weight √(w_old w_new)).
    Shapes carry the bright sample's own mean shear response."""
    m = new["SNR"] >= measure.BRIGHT_SNR
    mean_r = lambda g: np.average(g["R_DIAG"], weights=g["w"])  # noqa: E731
    scale = dict(old=BRIGHT_SCALE_OLD, new=mean_r(new) / mean_r(new[m]))
    old, new = old[old["SNR"] >= measure.BRIGHT_SNR], new[m]

    def get(g, *cats, w=None):
        w = g["w"].to_numpy(float) if w is None else w
        return measure.bin_pair_bb(
            g["RA"].to_numpy(float),
            g["Dec"].to_numpy(float),
            w,
            np.ones(len(g), int),
            {k: scale[k] * c[["e1", "e2"]].to_numpy(float).T for k, c in cats},
            nrot,
            pairs=((1, 1),),
        )

    o = old[old["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    o, n = o.loc[ids], n.loc[ids]
    w = np.sqrt(o["w"].to_numpy(float) * n["w"].to_numpy(float))
    return dict(
        n_old=len(old),
        n_new=len(new),
        old=get(old, ("old", old))["old"],
        new=get(new, ("new", new))["new"],
        matched=get(o, ("old", o), ("new", n), w=w),
    )


def bin_pairs(old, new, nrot=20):
    """:func:`measure.bin_pair_bb` of each catalogue on its own galaxies, and
    ``matched`` on the galaxies with a tomographic bin in both (the release's
    bins, weight √(w_old w_new)). ``None`` where a catalogue lacks a bin."""

    def get(g, *cats, w=None):
        w = g["w"].to_numpy(float) if w is None else w
        return measure.bin_pair_bb(
            g["RA"].to_numpy(float),
            g["Dec"].to_numpy(float),
            w,
            g["TOM_BIN_ID"].to_numpy(),
            {k: c[["g1", "g2"]].to_numpy(float).T for k, c in cats},
            nrot,
        )

    if not all({1, 2, 3, 4} <= set(g["TOM_BIN_ID"]) for g in (old, new)):
        return None
    o = old[old["TOM_BIN_ID"] > 0].set_index("OBJECT_ID")
    n = new[(new["OBJECT_ID"] >= 0) & (new["TOM_BIN_ID"] > 0)].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    o, n = o.loc[ids], n.loc[ids]
    return dict(
        old=get(old, ("old", old))["old"],
        new=get(new, ("new", new))["new"],
        matched=get(
            o, ("old", o), ("new", n), w=np.sqrt(o["w"].to_numpy(float) * n["w"].to_numpy(float))
        ),
    )


def corrections(score):
    """Read the paired Δα through the star-side terms: with v2.0.1's
    full-survey β, η, ``Δα_corr = Δα − β Δs_de|p − η Δs_q|p`` (Δ = new − old
    of each catalogue's own reserve-star slopes). Also the ratio of mean
    responses (trace) per sample."""
    for name, v in score["paired"]["samples"].items():
        so = (score["old"].get("leakage") or {}).get(name, {}).get("one_point")
        sn = (score["new"].get("leakage") or {}).get(name, {}).get("one_point")
        if so and sn and name in measure.BETA_ETA_V201:
            beta, eta = measure.BETA_ETA_V201[name]
            v["delta_alpha_corr"] = (
                v["delta_alpha"]
                - beta * (sn["s_de_p"] - so["s_de_p"])
                - eta * (sn["s_q_p"] - so["s_q_p"])
            )
            v["sigma_delta_alpha_corr"] = math.sqrt(
                v["sigma_delta_alpha"] ** 2
                + sum(
                    (c * sn[f"sigma_{k}"]) ** 2 + (c * so[f"sigma_{k}"]) ** 2
                    for c, k in ((beta, "s_de_p"), (eta, "s_q_p"))
                )
            )
        ro, rn = (
            np.array(
                score[k]["response"]["bins"][name[3:]]
                if name.startswith("bin")
                else score[k]["response"]["R"]
            )
            for k in ("old", "new")
        )
        v["response_ratio"] = float(np.trace(rn) / np.trace(ro))


def revisions():
    """The commit of each measuring package's checkout (``None`` when it is
    installed from the image rather than a checkout)."""
    import shear_psf_leakage

    import sp_validation

    out = {}
    for m in (sp_validation, shear_psf_leakage):
        r = subprocess.run(
            ["git", "-C", str(Path(m.__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        out[m.__name__] = r.stdout.strip() or None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--old", required=True, help="release patch catalogue directory")
    p.add_argument("--new", required=True, help="stack patch catalogue directory")
    p.add_argument("--old-measured", required=True)
    p.add_argument("--new-measured", required=True)
    p.add_argument("--old-bmodes", help="the old catalogue's B modes (measure --parts bmodes)")
    p.add_argument("--new-bmodes", help="the new catalogue's B modes")
    p.add_argument("--out", required=True, help="scorecard JSON")
    p.add_argument("--hscz", help="directory of the HSC-z pilot's <tile>.npz shapes")
    p.add_argument(
        "--ccd-stars",
        help="star catalogue keeping every CCD (v2.0.0's), to count the listed CCDs on the tiles",
    )
    p.add_argument(
        "--epochs",
        help="HATS catalogue of each object's epochs (v2.0.0 comprehensive), for the r − z intra-CCD read",
    )
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    score = dict(meta=dict(old=a.old, new=a.new, code=revisions()))
    cats = {}
    for k, d, m, b in (
        ("old", a.old, a.old_measured, a.old_bmodes),
        ("new", a.new, a.new_measured, a.new_bmodes),
    ):
        gal, _, rec, meta = cats[k] = catalogues.load(d)
        score[k] = json.loads(Path(m).read_text())
        if b:
            score[k]["bmodes"] = json.loads(Path(b).read_text())["bmodes"]
        score[k]["catalogue"] = meta
        score[k]["response"] = dict(
            R=rec["R"],
            c_e=rec.get("c_e"),
            estimator=rec.get("estimator", "total"),
            bins={b: r["R"] for b, r in rec.get("bins", {}).get("records", {}).items()},
        )
        score[k]["mean_shear_uncorrected"] = mean_shear(gal, rec)
        if "ON_LISTED" in gal and gal["ON_LISTED"].any():
            m = gal["ON_LISTED"].to_numpy(bool)
            g = gal[m]
            score[k]["listed_galaxies"] = dict(
                n=int(m.sum()),
                fraction=float(m.mean()),
                **measure.one_point_alpha(
                    np.array([g["e1"], g["e2"]], float),
                    np.array([g["e1_PSF"], g["e2_PSF"]], float),
                    g["w"].to_numpy(),
                    g["TILE_KEY"].to_numpy(),
                ),
            )
    if a.ccd_stars:
        listed = catalogues.listed_ccds(cats["old"][3]["tiles"], a.ccd_stars)
        cut = set(cats["new"][3]["psf_ccds"].get("declined", []))
        score["listed_ccds"] = dict(
            listed, declined_by_new=sum(k in cut for k in listed["keys"])
        )
    score["paired"] = paired(
        cats["old"][0], cats["new"][0], cats["old"][2], cats["new"][2], a.threads,
        stars={k: c[1] for k, c in cats.items() if c[1] is not None},
    )
    score["bin_pairs"] = bin_pairs(cats["old"][0], cats["new"][0])
    score["bright"] = bright(cats["old"][0], cats["new"][0])
    corrections(score)
    if a.hscz:
        score["hscz"] = hscz.score(
            {k: c[0] for k, c in cats.items()},
            a.hscz,
            cats["old"][3]["tiles"],
            epochs=a.epochs,
            stars=a.ccd_stars,
        )
    score = measure.clean(score)
    measure.assert_blind(score)
    Path(a.out).write_text(json.dumps(score, indent=1) + "\n")


if __name__ == "__main__":
    main()
