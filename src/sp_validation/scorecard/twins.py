"""Mock twins through the scorecard: what each statistic scatters by on a patch.

A patch's twins (:mod:`sp_validation.mocks.twins`) are measured with exactly
the call the data go through (:func:`sp_validation.scorecard.measure.measure`,
unblinded since they carry no real signal), in three variants: ``clean``
(pure E, no leakage), ``alpha`` (``ALPHA * e_PSF`` added) and ``bmode`` (the
twin's B field at amplitude ``B_SCALE``). :func:`summarise` turns the ensemble
into the scorecard's error model:

- **null calibration** (``clean``): for every χ²-type B-mode statistic the
  distribution of the scorecard's own PTE over pure-E twins, uniform when its
  error model is right, and the twin scatter of each element against the
  quoted error;
- **leakage**: the τ-fit α on clean twins (truth 0) and α-injected twins
  (truth ``ALPHA``): bias, scatter and coverage of the quoted 1σ error, and
  the paired response (injected − clean, same twin) per unit α;
- **B injection**: mean recovered pseudo-Cℓ BB against the injected spectrum;
- **data**: given the patch's (blind) ``measured.json``, empirical PTEs, the
  fraction of clean twins with a χ² at least the data's, and the twin
  significance of its α.

    python -m sp_validation.scorecard.twins measure --patch CATDIR --twins twins.npz \
        --variant clean --first 0 --count 5 --nz RELEASE/nz --npatch-from META --out chunk.json
    python -m sp_validation.scorecard.twins ensemble --clean C... --alpha A... --bmode B... \
        --nz RELEASE/nz [--data measured.json] --out twins.json

Paired twins (:func:`sp_validation.mocks.twins.paint_partner`) of the release
and a stack on the same tiles go through the scorecard's paired view
(:func:`sp_validation.scorecard.score.paired`): :func:`summarise_pairs` gives
every scalar the paired view reports (Δα, Δc, the B modes of new − old and
their PTEs, the paired pseudo-Cℓ bands) its twin quantiles and the data's
empirical PTE.

    python -m sp_validation.scorecard.twins measure-pairs --old OLDDIR --new NEWDIR \
        --old-twins OLD.npz --new-twins NEW.npz --first 0 --count 5 --out chunk.json
    python -m sp_validation.scorecard.twins pairs --runs C... [--data scorecard.json] --out pairs.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from sp_validation.mocks import twins as mt

from . import catalogues, measure, score

ALPHA = 0.03
B_SCALE = 0.3
VARIANTS = {"clean": {}, "alpha": {"alpha": ALPHA}, "bmode": {"b_scale": B_SCALE}}
STATS = {
    "cosebis_1_250": lambda b: b["cosebis"]["1_250"],
    "cosebis_1_12": lambda b: b["cosebis"]["1_12"],
    "pure_eb": lambda b: b["pure_eb"],
}


def measure_twins(patch, twins_file, variant, first, count, nz_dir, npatch, threads, nrot=20):
    """Measured twins ``first .. first+count-1`` of one painted sky, as a list."""
    gal, stars, _, _ = catalogues.load(patch)
    theory = measure.release_theory(nz_dir, None)
    twin = mt.load_twin(twins_file)
    workspaces = {}  # one pseudo-Cℓ coupling per sample, shared by every twin
    out, start = [], time.perf_counter()
    for k in range(first, min(first + count, len(twin["s1"]))):
        mock = mt.compose(gal, twin, k, **VARIANTS[variant])
        r = measure.measure(mock, stars, theory, blind=False, threads=threads, npatch=npatch,
                            nrot=nrot, parts=("shear", "leakage", "bmodes"), workspaces=workspaces)
        r["twin"] = dict(twins=str(twins_file), placement=k, variant=variant, **VARIANTS[variant])
        out.append(measure.clean(r))
        print(f"[{time.perf_counter() - start:6.0f}s] placement {k}", flush=True)
    return out


def measure_pairs(old_dir, new_dir, old_twins, new_twins, first, count, threads, nrot=20):
    """The scorecard's paired view of twins ``first .. first+count-1`` of two
    catalogues painted in step, as a list. Twins carry no additive bias, so
    each side's record goes in with ``c_e`` zero and Δc scatters about zero;
    the real stars go in for the difference field's star crosses."""
    old, s_old, rec_old, _ = catalogues.load(old_dir)
    new, s_new, rec_new, _ = catalogues.load(new_dir)
    rec_old, rec_new = ({**r, "c_e": [0.0, 0.0]} for r in (rec_old, rec_new))
    stars = {k: s for k, s in (("old", s_old), ("new", s_new)) if s is not None}
    to, tn = mt.load_twin(old_twins), mt.load_twin(new_twins)
    out, start = [], time.perf_counter()
    for k in range(first, min(first + count, len(to["s1"]))):
        r = score.paired(mt.compose(old, to, k), mt.compose(new, tn, k), rec_old, rec_new,
                         threads, nrot, stars=stars)
        r["twin"] = dict(old=str(old_twins), new=str(new_twins), placement=k)
        out.append(measure.clean(r))
        print(f"[{time.perf_counter() - start:6.0f}s] placement {k}", flush=True)
    return out


SKIP = {"cov", "cov_B", "twin", "ell", "ell_lo", "theta"}


def scalars(obj, path=""):
    """Every number in a nested result, keyed by its path (lists by index)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP:
                yield from scalars(v, f"{path}/{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from scalars(v, f"{path}/{i}")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and obj is not None:
        yield path, float(obj)


def summarise_pairs(runs, data=None):
    """Twin quantiles of every scalar of the paired view, and with ``data``
    (a scorecard.json) its value and empirical PTE: for a χ² the fraction
    of twins at least as large, otherwise two-sided about the twin median."""
    per = {}
    for r in runs:
        for k, v in scalars(r):
            per.setdefault(k, []).append(v)
    values = data and dict(scalars(data["paired"]))
    rng = np.random.default_rng(0)
    for k in [k for k in values or {} if k.endswith("/delta_alpha_corr")]:
        # A twin has no star-side terms: its Δα_corr is its Δα plus the noise
        # of the data's star terms, their share of σ(Δα_corr).
        head = k.rsplit("/", 1)[0] + "/"
        raw = per.get(head + "delta_alpha")
        if raw is not None:
            star = np.sqrt(max(values[head + "sigma_delta_alpha_corr"] ** 2 - values[head + "sigma_delta_alpha"] ** 2, 0))
            per[k] = list(np.asarray(raw) + star * rng.standard_normal(len(raw)))
    out = dict(n=len(runs), stats={})
    for k, v in per.items():
        x = np.asarray(v)
        x = x[np.isfinite(x)]
        if len(x) < len(runs) // 2 or not np.any(x != x[0]):
            continue
        q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
        row = dict(n=len(x), mean=float(x.mean()), std=float(x.std(ddof=1)), q=q.tolist())
        if values and k in values:
            d = values[k]
            pte = np.mean(x >= d) if k.rsplit("/", 1)[-1].startswith("chi2") else np.mean(np.abs(x - q[2]) >= abs(d - q[2]))
            row.update(data=d, empirical_pte=float(pte))
        out["stats"][k] = row
    return out


def chi2_of(stat):
    """χ² and PTE of a B-mode block as the scorecard reports them."""
    if "chi2_B" in stat:
        return stat["chi2_B"], stat["pte_B"]
    return stat["chi2_noise_only"], stat["pte_noise_only"]


def b_stats(result, sample):
    b = result["bmodes"][sample]
    out = {k: chi2_of(f(b)) for k, f in STATS.items()}
    if "pseudo_cl" in b:
        out["pseudo_cl_bb"] = chi2_of(b["pseudo_cl"])
    return out


def leak(result, sample):
    """(α, σ_α) of the scorecard's τ fit (gls), NaN where it has none."""
    lk = result["leakage"][sample]
    a, e = lk["gls"]["alpha"] if "gls" in lk else (lk["alpha"], lk["sigma_alpha"])
    return (np.nan if a is None else a, np.nan if e is None else e)


def leak_stats(a, e, truth):
    ok = np.isfinite(a) & np.isfinite(e)
    a, e = a[ok], e[ok]
    if len(a) < 2:
        return dict(n=int(len(a)))
    return dict(
        n=int(len(a)), truth=truth, median=float(np.median(a)), bias=float(np.median(a) - truth),
        twin_std=float(a.std(ddof=1)), twin_mad_sigma=float(1.4826 * np.median(np.abs(a - np.median(a)))),
        quoted_sigma_median=float(np.median(e)), coverage_1sigma=float(np.mean(np.abs(a - truth) < e)),
    )


def summarise(runs, data=None):
    """The ensemble summary of ``runs`` (variant → list of measured twins),
    with the data's empirical PTEs when ``data`` (a measured.json) is given."""
    clean = runs["clean"]
    samples = [s for s in clean[0]["bmodes"] if s in clean[0]["leakage"]]
    summary = dict(n={v: len(r) for v, r in runs.items()}, alpha_injected=ALPHA, b_scale=B_SCALE)
    by_twin = {(r["twin"]["twins"], r["twin"]["placement"]): r for r in clean}
    for s in samples:
        keys = list(b_stats(clean[0], s))
        per = {k: np.array([b_stats(r, s)[k] for r in clean], float) for k in keys}
        block = {}
        for k in keys:
            chi2, pte = per[k].T
            block[k] = dict(
                pte_frac_below_0p05=float(np.mean(pte < 0.05)), pte_frac_below_0p01=float(np.mean(pte < 0.01)),
                pte_median=float(np.median(pte)), chi2_mean=float(chi2.mean()), chi2_p95=float(np.percentile(chi2, 95)),
                pte_hist=np.histogram(pte, bins=10, range=(0, 1))[0].tolist(),
            )
        for cut in ("1_250", "1_12"):
            if cut not in clean[0]["bmodes"][s]["cosebis"]:
                continue
            bn = np.array([r["bmodes"][s]["cosebis"][cut]["Bn"] for r in clean])
            sig = np.array([r["bmodes"][s]["cosebis"][cut]["sigma_Bn"] for r in clean])
            block[f"cosebis_{cut}"]["twin_std_over_quoted_sigma"] = (bn.std(0, ddof=1) / sig.mean(0)).tolist()
        if "pseudo_cl" in clean[0]["bmodes"][s]:
            cl = np.array([r["bmodes"][s]["pseudo_cl"]["cl_bb"] for r in clean])
            sig = np.array([r["bmodes"][s]["pseudo_cl"]["sigma_noise_only"] for r in clean])
            block["pseudo_cl_bb"]["twin_std_over_quoted_sigma"] = (cl.std(0, ddof=1) / sig.mean(0)).tolist()
            if runs.get("bmode"):
                ell = np.array(clean[0]["bmodes"][s]["pseudo_cl"]["ell"])
                injected = B_SCALE**2 * mt.B_AMPLITUDE * np.exp(-((ell / 2000) ** 2))
                got = np.array([r["bmodes"][s]["pseudo_cl"]["cl_bb"] for r in runs["bmode"]])
                block["bmode_injection"] = dict(
                    ell=ell.tolist(), injected=injected.tolist(),
                    recovered_over_injected=((got.mean(0) - cl.mean(0)) / injected).tolist(),
                    error_of_ratio=(got.std(0, ddof=1) / np.sqrt(len(got)) / injected).tolist(),
                    pseudo_cl_pte_median=float(np.median([chi2_of(r["bmodes"][s]["pseudo_cl"])[1] for r in runs["bmode"]])),
                    cosebis_1_250_pte_median=float(np.median([r["bmodes"][s]["cosebis"]["1_250"]["pte_B"] for r in runs["bmode"]])),
                )
        chi2 = np.array([r["leakage"][s].get("chi2", np.nan) for r in clean], float)
        block["tau_fit_chi2"] = dict(
            dof=clean[0]["leakage"][s].get("dof"), mean=float(np.nanmean(chi2)),
            q=np.nanpercentile(chi2, [2.5, 16, 50, 84, 97.5]).tolist(),
        )
        one = np.array([r["leakage"][s].get("one_point", {}).get("alpha_1pt", np.nan) for r in clean], float)
        if np.isfinite(one).sum() > 1:
            block["alpha_1pt"] = dict(twin_std=float(np.nanstd(one, ddof=1)), median=float(np.nanmedian(one)),
                                      q=np.nanpercentile(one, [2.5, 16, 50, 84, 97.5]).tolist())
        for v, truth in (("clean", 0.0), ("alpha", ALPHA)):
            if runs.get(v):
                a, e = np.array([leak(r, s) for r in runs[v]]).T
                block[f"alpha_{v}"] = leak_stats(a, e, truth)
        pairs = [leak(r, s)[0] - leak(by_twin[(r["twin"]["twins"], r["twin"]["placement"])], s)[0]
                 for r in runs.get("alpha", []) if (r["twin"]["twins"], r["twin"]["placement"]) in by_twin]
        d = np.array([x for x in pairs if np.isfinite(x)]) / ALPHA
        if len(d) > 1:
            block["alpha_response"] = dict(n=len(d), median=float(np.median(d)), err=float(d.std(ddof=1) / np.sqrt(len(d))))
        if data is not None and s in data.get("bmodes", {}):
            ds = b_stats(data, s)
            row = dict(empirical_pte={k: float(np.mean(per[k][:, 0] >= ds[k][0])) for k in keys},
                       quoted_pte={k: ds[k][1] for k in keys})
            if s in data.get("leakage", {}):
                row["tau_fit_chi2"] = dict(value=data["leakage"][s]["chi2"],
                                           empirical_pte=float(np.nanmean(chi2 >= data["leakage"][s]["chi2"])))
                op = data["leakage"][s].get("one_point", {}).get("alpha_1pt")
                if op is not None and "alpha_1pt" in block:
                    tw = one[np.isfinite(one)]
                    row["alpha_1pt"] = dict(value=op, sigma_from_twins=float((op - np.median(tw)) / tw.std(ddof=1)),
                                            empirical_pte_two_sided=float(np.mean(np.abs(tw - np.median(tw)) >= abs(op - np.median(tw)))))
                a = leak(data, s)[0]
                tw = np.array([leak(r, s)[0] for r in clean])
                tw = tw[np.isfinite(tw)]
                row["alpha"] = dict(value=a, twin_std=float(tw.std(ddof=1)),
                                    sigma_from_twins=float((a - np.median(tw)) / tw.std(ddof=1)),
                                    empirical_pte_two_sided=float(np.mean(np.abs(tw - np.median(tw)) >= abs(a - np.median(tw)))))
            block["data"] = row
        block["xip_twin_mean"] = dict(
            theta=clean[0]["bmodes"][s]["xi"]["theta"],
            xip=np.mean([r["bmodes"][s]["xi"]["xip"] for r in clean], 0).tolist(),
            err=(np.std([r["bmodes"][s]["xi"]["xip"] for r in clean], 0, ddof=1) / np.sqrt(len(clean))).tolist(),
        )
        summary[s] = block
    return summary


def read_runs(paths):
    return [r for p in paths for r in json.loads(Path(p).read_text())]


def main(argv=None):
    p = argparse.ArgumentParser(description="Mock twins through the scorecard.")
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--patch", required=True, help="patch catalogue directory")
    m.add_argument("--twins", required=True, help="painted sky (sp_validation.mocks.twins paint)")
    m.add_argument("--variant", choices=VARIANTS, required=True)
    m.add_argument("--first", type=int, required=True)
    m.add_argument("--count", type=int, required=True)
    m.add_argument("--nz", required=True, help="release nz/ directory")
    m.add_argument("--npatch-from", required=True, help="meta.json whose area sets the jackknife regions")
    m.add_argument("--nrot", type=int, default=20)
    m.add_argument("--out", required=True)
    e = sub.add_parser("ensemble")
    for v in VARIANTS:
        e.add_argument(f"--{v}", nargs="*", default=[])
    e.add_argument("--data", nargs="*", default=[], help="the patch's measured.json (and bmodes.json)")
    e.add_argument("--out", required=True)
    m = sub.add_parser("measure-pairs")
    for k in ("old", "new"):
        m.add_argument(f"--{k}", required=True, help=f"{k} patch catalogue directory")
        m.add_argument(f"--{k}-twins", required=True, help=f"painted twins of the {k} catalogue")
    m.add_argument("--first", type=int, required=True)
    m.add_argument("--count", type=int, required=True)
    m.add_argument("--nrot", type=int, default=20)
    m.add_argument("--out", required=True)
    e = sub.add_parser("pairs")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--data", help="the patch's scorecard.json")
    e.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.command == "measure":
        npatch = max(20, int(round(json.loads(Path(a.npatch_from).read_text())["area_deg2"])))
        runs = measure_twins(a.patch, a.twins, a.variant, a.first, a.count, a.nz, npatch,
                             int(os.environ.get("OMP_NUM_THREADS", 1)), a.nrot)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".tmp").write_text(json.dumps(runs))
        out.with_suffix(".tmp").replace(out)
    elif a.command == "measure-pairs":
        runs = measure_pairs(a.old, a.new, a.old_twins, a.new_twins, a.first, a.count,
                             int(os.environ.get("OMP_NUM_THREADS", 1)), a.nrot)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".tmp").write_text(json.dumps(runs))
        out.with_suffix(".tmp").replace(out)
    elif a.command == "pairs":
        data = json.loads(Path(a.data).read_text()) if a.data else None
        Path(a.out).write_text(json.dumps(summarise_pairs(read_runs(a.runs), data), indent=1) + "\n")
    else:
        runs = {v: read_runs(getattr(a, v)) for v in VARIANTS}
        data = {}
        for f in a.data:
            data.update(json.loads(Path(f).read_text()))
        Path(a.out).write_text(json.dumps(summarise(runs, data or None), indent=1) + "\n")


if __name__ == "__main__":
    main()
