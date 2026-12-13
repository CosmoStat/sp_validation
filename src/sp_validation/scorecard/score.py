"""Score a patch: the release and a stack's catalogue on the same tiles, side by side.

    python -m sp_validation.scorecard.score --old OLD --new NEW \
        --old-measured OLD.json --new-measured NEW.json --out scorecard.json

Both catalogue directories are :mod:`sp_validation.scorecard.catalogues`
products and both measurements :mod:`sp_validation.scorecard.measure` outputs.
To them the score adds each catalogue's record and response, and the paired
view: the galaxies present in both (same ``OBJECT_ID``), in which shape noise
cancels, ``Δe = e_new − e_old``, its response to the PSF, read through the
star-side terms, and the amplitude of new shear on old. With ``--hscz``, the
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


def paired(old, new):
    """Matched galaxies (same OBJECT_ID): counts, and per sample (``all`` on
    ``e``, ``binK`` on ``g`` of the galaxies v2.0.1 puts in bin K) the mean and
    rms of Δ = new − old and the one-point leakage slope of Δ on the PSF
    ellipticity (Δα, on v2.0.1's PSF at the galaxy), and the amplitude (slope
    of new shear on old), with tile jackknife errors. Shape noise cancels in Δ."""
    o = old.set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    o, n = o.loc[ids], n.loc[ids]
    tb_o, tb_n = o["TOM_BIN_ID"].to_numpy(), n["TOM_BIN_ID"].to_numpy()
    out = dict(
        n_old=int(len(old)),
        n_new=int(len(new)),
        n_matched=int(len(ids)),
        new_only=int(len(new) - len(ids)),
        old_only=int(len(old) - len(ids)),
        bin_agreement=float(np.mean(tb_o == tb_n)),
        samples={},
    )
    w = np.sqrt(o["w"].to_numpy() * n["w"].to_numpy())
    for name in measure.SAMPLES:
        c = ("e1", "e2") if name == "all" else ("g1", "g2")
        m = np.ones(len(ids), bool) if name == "all" else tb_o == int(name[3:])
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
        wm = w[m]
        tiles = o["TILE_KEY"].to_numpy()[m]
        r = measure.one_point_alpha(d, p, wm, tiles)
        eo = np.array([o[c[0]].to_numpy()[m], o[c[1]].to_numpy()[m]], float)
        en = np.array([n[c[0]].to_numpy()[m], n[c[1]].to_numpy()[m]], float)
        amp = measure.one_point_alpha(en, eo, wm, tiles)
        out["samples"][name] = dict(
            n=int(m.sum()),
            delta_alpha=r["alpha"],
            sigma_delta_alpha=r["sigma_alpha"],
            mean_d1=float(np.average(d[0], weights=wm)),
            mean_d2=float(np.average(d[1], weights=wm)),
            rms_d=float(math.sqrt(0.5 * np.average(d[0] ** 2 + d[1] ** 2, weights=wm))),
            corr_1=float(
                np.corrcoef(o[c[0]].to_numpy()[m], n[c[0]].to_numpy()[m])[0, 1]
            ),
            amplitude=amp["alpha"],
            sigma_amplitude=amp["sigma_alpha"],
        )
    return out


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
                score[k]["response"]["R"]
                if name == "all"
                else score[k]["response"]["bins"][name[3:]]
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
    p.add_argument("--out", required=True, help="scorecard JSON")
    p.add_argument("--hscz", help="directory of the HSC-z pilot's <tile>.npz shapes")
    a = p.parse_args(argv)
    score = dict(meta=dict(old=a.old, new=a.new, code=revisions()))
    cats = {}
    for k, d, m in (("old", a.old, a.old_measured), ("new", a.new, a.new_measured)):
        gal, _, rec, meta = cats[k] = catalogues.load(d)
        score[k] = json.loads(Path(m).read_text())
        score[k]["catalogue"] = meta
        score[k]["response"] = dict(
            R=rec["R"],
            c_e=rec.get("c_e"),
            estimator=rec.get("estimator", "total"),
            bins={b: r["R"] for b, r in rec.get("bins", {}).get("records", {}).items()},
        )
    score["paired"] = paired(cats["old"][0], cats["new"][0])
    corrections(score)
    if a.hscz:
        score["hscz"] = hscz.score(
            {k: c[0] for k, c in cats.items()}, a.hscz, cats["old"][3]["tiles"]
        )
    score = measure.clean(score)
    measure.assert_blind(score)
    Path(a.out).write_text(json.dumps(score, indent=1) + "\n")


if __name__ == "__main__":
    main()
