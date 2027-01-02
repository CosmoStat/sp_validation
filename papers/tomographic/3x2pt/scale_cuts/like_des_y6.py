"""The DES-like analysis of UNIONS (config/unions_like_des_y6.yaml), and DES Y6 itself
through the same code, on noiseless vectors at DES's own input point
(arXiv:2601.14859, Table I).

    python like_des_y6.py tables --inputs INPUTS.yaml --out DIR
    python like_des_y6.py build {unions,des} --inputs INPUTS.yaml --out DIR [--nonlinear]
    python like_des_y6.py cuts --out DIR      # DES's shear rule on DES, then on UNIONS
    python like_des_y6.py offsets --out DIR   # projection offsets, and DES's gates
    python like_des_y6.py departures --out DIR  # what UNIONS can't copy, one at a time
    python like_des_y6.py chain {unions,des} --inputs INPUTS.yaml --out DIR [--nonlinear]

``build`` writes the model on every point, its derivatives, the covariance and what
each of DES's contaminants adds. No measured vector enters: of DES's public file only
the covariance, angles and n(z) are read. ``INPUTS.yaml`` names the files and survey
numbers that the recipes leave to the data roots (:func:`load`).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from sp_validation import recipe_3x2pt
from sp_validation.cloe import operators as ops
from sp_validation.cloe.survey import Survey
from sp_validation.linear_posterior import LinearModel, LinearPosterior, marginalised
from sp_validation.scale_cuts import angular_cuts, shifts

HERE = Path(__file__).parent
CONFIG = HERE.parent / "config"
FULL_SKY = 41252.96125
EVERY = dict(families=["GG", "GL", "LL"], lens_autos_only=True)
#: DES's methods paper, Table I: biases of the six MagLim bins.
DES_B1 = [1.54, 1.81, 1.85, 1.76, 1.93, 1.90]
DES_B2 = [0.28, 0.50, 0.53, 0.46, 0.59, 0.57]
RMIN = {"linear": {"GG": 9.0, "GL": 6.0}, "nonlinear": {"GG": 4.0, "GL": 4.0}}


# ---- the two surveys ------------------------------------------------------------------
def _recipe(name):
    return recipe_3x2pt.load_recipe(
        CONFIG / name,
        None,
        load_yaml=lambda p: yaml.safe_load(Path(p).read_text()),
        localise=None,
    )


def load(which, inputs, nonlinear=False):
    if which == "unions":
        recipe = _recipe("unions_like_des_y6.yaml")
        survey = Survey(recipe)
        survey.__dict__["source_survey"] = inputs["unions"]["source_survey"]
    else:
        recipe = _recipe("des_y6.yaml")
        tables = Path(inputs["des"]["tables"])
        recipe["cosmology"] = _recipe("unions_like_des_y6.yaml")["cosmology"]
        recipe["lenses"].update(nz=str(tables / "nz_lens.txt"), bias=DES_B1)
        recipe["lenses"].pop("w_correction"), recipe["lenses"].pop("cl_correction")
        recipe["sources"]["nz"] = str(tables / "nz_source.txt")
        recipe["sources"]["m"] = inputs["des"]["m"]
        recipe["probe"]["nz_modes"] = str(tables / "nz_modes.npz")
        survey = Survey(recipe)
        survey.__dict__["source_survey"] = [{}] * 4
    if nonlinear:
        rest = {k: survey.__dict__["source_survey"] for k in ("source_survey",)}
        survey = survey.model("nonlinear")
        survey.__dict__.update(rest)
    return survey


def b2_of(which, survey):
    """{name: {b2_i}}: the quadratic biases put into a contaminated vector."""
    from sp_validation.cloe.theory import halo_b2

    b1 = np.array([survey.truth[f"bias_{i}"] for i in range(survey.n_lens)])
    line = np.polyval(np.polyfit(DES_B1, DES_B2, 1), b1)
    out = {"DES relation": line}
    if which == "unions":
        out = {"galaxies": halo_b2(b1) + 0.45, **out}
    return {k: {f"b2_{i}": float(x) for i, x in enumerate(v)} for k, v in out.items()}


def des_tables(public, out):
    """DES's n(z) and redshift modes from its public files, without the chain that
    correlates modes and shear bias: unit priors, as in the methods paper."""
    from astropy.io import fits

    out.mkdir(parents=True, exist_ok=True)
    file = next(public.glob("3x2pt_*.fits"))
    z = np.arange(300) * 0.01
    with fits.open(file) as f:
        for name, n in (("nz_lens", 6), ("nz_source", 4)):
            cols = [np.asarray(f[name].data[f"BIN{i + 1}"], float) for i in range(n)]
            np.savetxt(out / f"{name}.txt", np.column_stack([z, *cols]))
    source = np.load(public / "U_source_v3d1.npz")["U"]
    lens = np.load(public / "U_lens_sompzwz.npz")
    grid = np.arange(-5, 5.05, 0.1)
    names, directions, tables = [], [], []
    for k, u in enumerate(source):
        d = np.zeros((10, len(z)))
        d[6:, 1:] = u
        names.append(f"u_{k}"), directions.append(d), tables.append(grid)
    for i in range(6):
        for k in range(3):
            d = np.zeros((10, len(z)))
            d[i, 1:] = lens["U"][k, i]
            names.append(f"u_{i}_{k}"), directions.append(d)
            tables.append(lens["pctile"][k, i])
    n = len(names)
    cov = np.eye(n + 4)
    cov[n:, n:] = np.loadtxt(public / "covmat_mdz.asc")[:4, :4]
    mean = np.r_[np.zeros(n), np.loadtxt(public / "mean_mdz.asc").ravel()[:4]]
    np.savez(
        out / "nz_modes.npz",
        param_names=names + [f"m_{i}" for i in range(4)],
        bins=[f"g{i}" for i in range(6)] + [f"l{i}" for i in range(4)],
        z=z,
        directions=directions,
        gauss_grid=grid,
        percentiles=tables,
        prior_mean=mean,
        prior_cov=cov,
    )


# ---- covariances ----------------------------------------------------------------------
def des_covariance(survey, public):
    """DES's public covariance and angles on the survey's points; not its vector."""
    from astropy.io import fits

    tables = dict(xip="xip", xim="xim", gammat="gammat", w="wtheta")
    rows, theta, n = [], [], len(survey.theta_nom)
    with fits.open(next(Path(public).glob("3x2pt_*.fits"))) as f:
        head = f["COVMAT"].header
        start = {head[f"NAME_{k}"]: head[f"STRT_{k}"] for k in range(4)}
        for _, stat, a, b in survey.real_blocks:
            t = f[tables[stat]].data
            pair = (t["BIN1"] == int(a[1:]) + 1) & (t["BIN2"] == int(b[1:]) + 1)
            k = np.flatnonzero(pair & (t["ANGBIN"] < n))
            k = k[np.argsort(t["ANGBIN"][k])]
            rows.append(start[tables[stat]] + k)
            theta.append(t["ANG"][k])
        rows = np.concatenate(rows)
        return np.asarray(f["COVMAT"].data, float)[np.ix_(rows, rows)]


def unions_covariance(survey, inputs, lmax):
    """Gaussian + super-sample + connected, without alignments (DES's choice), from sky
    fractions: no mask files are needed. The masks' coupling is left out."""
    import importlib.util

    from sp_validation import cloe

    spec = importlib.util.spec_from_file_location("seven_lens", inputs["ng_code"])
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)

    no_ia = survey.at(dict(A_IA=0.0, A2_IA=0.0))
    no_ia.__dict__["source_survey"] = survey.source_survey
    keys = ("ia_model", "magnification", "exact", "rsd", "engine", "ia_z_pivot")
    labels = [tuple(map(survey.label, p)) for p in survey.pairs]
    nz = {survey.label(f): (survey.z, n) for f, n in survey.nz.items()}
    cl, _ = cloe.predict_cl(
        {k: v for k, v in no_ia.truth.items() if k in _theory_names(survey)},
        labels,
        nz,
        lmax,
        n_massive_nu=survey["probe"]["n_massive_nu"],
        **{k: survey["probe"][k] for k in keys},
    )
    cl = np.asarray(cl)
    edges = survey.theta_edges * ops.ARCMIN
    op = {}
    for st in ("xip", "xim", "gammat", "w"):
        op[st] = np.concatenate(
            [
                ops.angular(
                    st,
                    edges[i : i + 2],
                    lmax,
                    max(48, int(0.6 * lmax * (edges[i + 1] - edges[i])) + 16),
                )
                for i in range(len(edges) - 1)
            ]
        )
    area = inputs["area_lens"], inputs["area_src"]
    f_l, f_s = area[0] / FULL_SKY, area[1] / FULL_SKY
    where = {f: i for i, f in enumerate(survey.fields)}
    signal = np.zeros((len(where), len(where), lmax + 1))
    for (a, b), c in zip(survey.pairs, cl):
        signal[where[a], where[b]] = signal[where[b], where[a]] = c
    noise = np.array([survey.variance(f) / survey.density(f) for f in survey.fields])
    full = signal.copy()
    full[range(len(where)), range(len(where))] += noise[:, None]
    weight = 1.0 / (2.0 * np.arange(lmax + 1) + 1.0)
    blocks = [
        (st, where[a], where[b], a[0] + b[0]) for _, st, a, b in survey.real_blocks
    ]
    n = len(survey.theta_nom)
    cov = np.zeros((len(blocks), n, len(blocks), n))
    sky = {"ll": f_s, "gl": f_l, "gg": f_l}
    one = np.diag(noise)
    for i, (s1, a, b, k1) in enumerate(blocks):
        for j in range(i, len(blocks)):
            s2, c, d, k2 = blocks[j]
            both = f_s if k1 == k2 == "ll" else min(f_l, f_s)
            x = full[a, c] * full[b, d] + full[a, d] * full[b, c]
            x = x - one[a, c] * one[b, d] - one[a, d] * one[b, c]
            block = both / sky[k1] / sky[k2] * (op[s1] * (x * weight)) @ op[s2].T
            cov[i, :, j], cov[j, :, i] = block, block.T
    ring = 2 * np.pi * -np.diff(np.cos(edges))
    for i, (st, a, b, k) in enumerate(blocks):
        v = noise[a] * noise[b] / (4 * np.pi * sky[k] * ring)
        v = v * (2 if k == "ll" else 1) * (2 if a == b else 1)
        if st == "w":
            v = v * (1 + op["w"] @ signal[a, b])
        cov[i, range(n), i, range(n)] += v
    size = len(blocks) * n
    ssc, cng = code.compute_real_ng_covariance(no_ia, op, *area)
    return cov.reshape(size, size), ssc, cng


def _theory_names(survey):
    """The input point without the names of the other cosmological basis."""
    other = {"Omega_m", "Omega_b", "A_s_1e9", "w0"}
    return set(survey.truth) - other


# ---- vectors --------------------------------------------------------------------------
def build(which, inputs, out, nonlinear=False, lmax=10000):
    import jax.numpy as jnp

    from sp_validation.cloe.probe import build_model

    survey = load(which, inputs, nonlinear)
    tag = f"{which}{'_nonlinear' if nonlinear else ''}"
    cov_file = out / f"cov_{which}.npz"
    if cov_file.exists():
        cov = np.load(cov_file)["cov"]
    else:
        if which == "des":
            cov, parts = des_covariance(survey, inputs["des"]["public"]), {}
        else:
            g, ssc, cng = unions_covariance(survey, inputs["unions"], lmax)
            cov, parts = g + ssc + cng, dict(gaussian=g, ssc=ssc, cng=cng)
        np.savez(cov_file, cov=0.5 * (cov + cov.T), **parts)
        print("covariance", cov.shape, flush=True)
    sacc = survey.sacc_real(np.zeros((len(survey.real_blocks), 20)), cov=cov)
    probe = survey.probe(statistic="xi", xi_operator="angular")
    priors = survey.priors
    point = dict(survey.fixed) | dict(survey.point)
    b2 = b2_of(which, survey)
    if nonlinear:
        point |= b2["galaxies" if which == "unions" else "DES relation"]
    like = build_model(probe, EVERY, sacc, list(priors), survey.fixed)
    print("model built", flush=True)

    def predict(lnp=None, extra=None, **options):
        names = list(priors) + list(extra or {})
        fixed = {k: v for k, v in survey.fixed.items() if k not in names}
        m = (
            like
            if not options
            else build_model(probe | options, EVERY, sacc, names, fixed)
        )
        get = m.space.getter(m.params({n: (point | (extra or {}))[n] for n in m.names}))
        cls, _ = m.theory.spectra(get, lnp=None if lnp is None else jnp.asarray(lnp))
        v = np.einsum("pbl,pl->pb", np.asarray(m.theory._operators), np.asarray(cls))
        return v.reshape(-1)[np.asarray(m.theory._selection)]

    base = predict()
    extra = {}
    # The gravity-only engine has one neutrino of fixed mass: its ratio to the feedback
    # engine, both with one, goes onto the baseline's power with three.
    fixed = dict(survey.fixed, m_nu=survey.truth["m_nu"])
    names = [n for n in priors if n != "m_nu"]

    def power(model):
        get = model.space.getter(model.params({n: point[n] for n in model.names}))
        return model.theory._make_perturbations(model.theory.cosmology(get))

    one = {
        e: power(
            build_model(
                probe | dict(engine=e, n_massive_nu=1), EVERY, sacc, names, fixed
            )
        )
        for e in ("camb_mead2020", probe["engine"])
    }
    dmo, fed, own = one["camb_mead2020"], one[probe["engine"]], power(like)
    assert np.allclose(dmo.k, own.k) and np.allclose(dmo.z, own.z)
    euclid = np.asarray(dmo.with_nbody_power(-1.0).lnp)  # Euclid Emulator 2
    gravity = np.asarray(own.lnp) + euclid - np.asarray(fed.lnp)
    from scipy.interpolate import RegularGridInterpolator

    gas = np.load(HERE / "flamingo_response.npz")
    k = np.asarray(own.k) / survey.truth["h"]
    table = RegularGridInterpolator(
        (gas["z"], np.log(gas["k"])), np.log(gas["bahamas_8p0"])
    )
    zz, kk = np.meshgrid(
        np.clip(own.z, gas["z"][0], gas["z"][-1]),
        np.clip(k, gas["k"][0], gas["k"][-1]),
        indexing="ij",
    )
    response = np.where(k < gas["k"][0], 0.0, table((zz, np.log(kk))))
    extra["gravity only"] = predict(lnp=gravity) - base
    extra["BAHAMAS 8.0"] = predict(lnp=gravity + response) - base
    if not nonlinear:
        for name, values in b2.items():
            loop = dict(nonlinear_bias=True, nlbias_coevolution=True)
            extra[f"nonlinear bias, {name}"] = predict(extra=values, **loop) - base
    print("contaminants done", flush=True)
    model = LinearModel.from_likelihood(like, priors, point)
    print("derivatives done", flush=True)
    off = np.abs(model.model0 - base) / np.sqrt(np.diag(like.cov))
    assert off.max() < 1e-3, off.max()
    chi = ops_chi(survey)
    shapes = marginalised(like.vector)
    np.savez(
        out / f"model_{tag}.npz",
        **{f: np.asarray(getattr(model, f)) for f in LinearModel.__dataclass_fields__},
        cov=like.cov,
        templates=np.zeros((len(base), 0)) if shapes is None else shapes,
        stat=[x.split(":")[0] for x, _ in like.labels],
        pair=[x.split(":")[1] for x, _ in like.labels],
        theta=[float(v) for _, v in like.labels],
        chi_h=chi,
        extra_names=list(extra),
        extra=list(extra.values()),
    )
    print("saved", tag, model.model0.shape, len(model.names), flush=True)


def ops_chi(survey):
    """h chi at each lens bin's mean redshift, Mpc/h."""
    from sp_validation.cloe.data import camb_background

    bg = camb_background(survey.reference)
    z = survey.z
    mean = [np.trapezoid(z * survey.nz[f"g{i}"], z) for i in range(survey.n_lens)]
    return np.array([float(bg.comoving_distance(m)) * survey.truth["h"] for m in mean])


# ---- cuts and offsets -----------------------------------------------------------------
class Built:
    """One file of :func:`build`, with the points DES's rules keep."""

    def __init__(self, path):
        z = np.load(path)
        names = LinearModel.__dataclass_fields__
        kw = {f: z[f] for f in names}
        for f in ("names", "derived_names"):
            kw[f] = tuple(map(str, kw[f]))
        self.model = LinearModel(**kw)
        self.cov, self.templates, self.theta = z["cov"], z["templates"], z["theta"]
        self.stat = np.array([SHORT[x] for x in z["stat"]])
        self.pair, self.chi_h = z["pair"], z["chi_h"]
        self.extra = dict(zip(map(str, z["extra_names"]), z["extra"]))
        self.angles = np.unique(self.theta)

    def shear(self, budget, shared=True, together=False, names=None):
        """{(statistic, pair): index of the first angle kept} of DES's rule: the worse of
        the gravity-only and high-feedback power adds less than ``budget`` to chi^2,
        ``shared`` over the groups or in each; xi+ and xi- apart or ``together``."""
        xi = np.flatnonzero(np.char.startswith(self.stat, "xi"))
        worst = np.array(
            [self.extra[k][xi] for k in names or ("gravity only", "BAHAMAS 8.0")]
        )
        cov = self.cov[np.ix_(xi, xi)]
        pairs = sorted(set(self.pair[xi]))
        if not together:
            label = np.array([f"{s}:{p}" for s, p in zip(self.stat[xi], self.pair[xi])])
            limit = budget / (len(set(label)) if shared else 1)
            cut = angular_cuts(worst, cov, label, self.theta[xi], limit)
            return {tuple(k.split(":")): self._index(v) for k, v in cut.items()}
        limit, out = budget / (len(pairs) if shared else 1), {}
        for p in pairs:
            # drop, one at a time, the smallest angle of the statistic that gains most
            first = {"xip": 0, "xim": 0}
            stats = [s for s in sorted(set(self.stat[xi]))]
            first = dict.fromkeys(stats, 0)

            def chi2(first):
                k = np.flatnonzero(
                    (self.pair[xi] == p)
                    & np.array(
                        [
                            self._index(t) >= first[s]
                            for s, t in zip(self.stat[xi], self.theta[xi])
                        ]
                    )
                )
                i = np.linalg.inv(cov[np.ix_(k, k)])
                return max(float(d[k] @ i @ d[k]) for d in worst)

            while chi2(first) >= limit and min(first.values()) < 19:
                trial = [{**first, s: first[s] + 1} for s in stats if first[s] < 19]
                first = min(trial, key=chi2)
            out.update({(s, p): i for s, i in first.items()})
        return out

    def _index(self, angle):
        if not np.isfinite(angle):
            return len(self.angles)
        return int(np.argmin(np.abs(np.log(self.angles / angle))))

    def rows(self, first, rmin, families="LL GL GG", drop=()):
        keep = np.zeros(len(self.theta), bool)
        for i, (s, p, t) in enumerate(zip(self.stat, self.pair, self.theta)):
            tracers = p.split("x")
            if s.startswith("xi"):
                keep[i] = "LL" in families and self._index(t) >= first[s, p]
                continue
            lens = [int(x[1:]) for x in tracers if x[0] == "G"]
            fam = "GG" if len(lens) == 2 else "GL"
            least = rmin[fam] / self.chi_h[lens[0]] / ops.ARCMIN
            keep[i] = fam in families and t >= least and lens[0] not in drop
        return np.flatnonzero(keep)

    def posterior(self, rows):
        return LinearPosterior(self.model, self.cov, rows, self.templates)


def published(built):
    """DES's first angles kept (des_y6.yaml), in the form of :meth:`Built.shear`."""
    cut = _recipe("des_y6.yaml")["real_cuts"]["linear"]
    out = {}
    for s, p in sorted(
        {(s, p) for s, p in zip(built.stat, built.pair) if s[:2] == "xi"}
    ):
        a, b = (x[1:] for x in p.split("x"))
        lo = cut[NAMES[s]][f"{a}-{b}"][0]
        out[s, p] = int(np.searchsorted(built.angles, lo))
    return out


SHORT = {
    "galaxy_shear_xi_plus": "xip",
    "galaxy_shear_xi_minus": "xim",
    "galaxy_shearDensity_xi_t": "gammat",
    "galaxy_density_xi": "w",
}
NAMES = {"xip": "xi_plus", "xim": "xi_minus"}
READINGS = {
    "5 in each": dict(shared=False),
    "5 shared": dict(shared=True),
    "5 in each, xi+ and xi- together": dict(shared=False, together=True),
    "5 shared, xi+ and xi- together": dict(shared=True, together=True),
}


def cuts(out):
    des, unions = (Built(out / f"model_{k}.npz") for k in ("des", "unions"))
    target, result = published(des), {"angles": des.angles.tolist()}

    def write(c):
        return {f"{s}:{p}": i for (s, p), i in c.items()}

    result["published"] = write(target)
    for name, how in READINGS.items():
        d, u = des.shear(5.0, **how), unions.shear(5.0, **how)
        off = np.array([d[k] - target[k] for k in target])
        result[name] = dict(
            des=write(d), unions=write(u), des_minus_published=off.tolist()
        )
        points = [
            sum(20 - i for (s, _), i in x.items() if s == t)
            for x in (target, d, u)
            for t in NAMES
        ]
        print(
            f"{name:34s} within one bin {np.sum(np.abs(off) <= 1):2d}/20, exact {np.sum(off == 0):2d},"
            f" mean {off.mean():+.2f}; points xi+ xi-: DES published {points[:2]}, DES ours {points[2:4]}, UNIONS {points[4:]}",
            flush=True,
        )
    (out / "cuts.json").write_text(json.dumps(result, indent=1))


def offsets(out, reading):
    known = json.loads((out / "cuts.json").read_text())

    def read(c):
        return {tuple(k.split(":")): i for k, i in c.items()}

    result = {}
    for which, first in (
        ("des", known["published"]),
        ("des", known[reading]["des"]),
        ("unions", known[reading]["unions"]),
    ):
        built = Built(out / f"model_{which}.npz")
        rows = built.rows(read(first), RMIN["linear"])
        post = built.posterior(rows)
        r = shifts(post, built.extra)
        name = which if first is not known["published"] else "des, published cuts"
        result[name] = r
        b = r["baseline"]
        print(
            name,
            len(rows),
            "points; offset S8 %+.2f Om %+.2f;"
            % (b["projection"]["S8"], b["projection"]["Omega_m"]),
            "sigma",
            {k: round(v, 4) for k, v in b["sigma"].items()},
            flush=True,
        )
        for k, v in r["shifts"].items():
            print(
                "   %-34s 2D %.2f  S8 %+.2f Om %+.2f  best fit S8 %+.2f  chi2 %.1f left %.1f"
                % (
                    k,
                    v["marginal"]["2d"],
                    v["marginal"]["S8"],
                    v["marginal"]["Omega_m"],
                    v["best_fit"]["S8"],
                    v["chi2"],
                    v["chi2_refit"],
                ),
                flush=True,
            )
    (out / "offsets.json").write_text(json.dumps(result, indent=1))


# ---- departures -----------------------------------------------------------------------
def departures(out):
    """Offsets and errors, linearized, with one departure from DES undone or made at a
    time: on UNIONS the calibration is swapped for DES's prior widths, on DES the lens
    bins UNIONS lacks are taken out."""
    known = json.loads((out / "cuts.json").read_text())
    result = {}

    def run(name, built, first, widths=None, drop=()):
        first = {tuple(k.split(":")): i for k, i in first.items()}
        rows = built.rows(first, RMIN["linear"], drop=drop)
        model = built.model
        if widths:
            sd = model.prior_sd.copy()
            for k, n in enumerate(model.names):
                for start, value in widths.items():
                    if n.startswith(start):
                        scale = np.atleast_1d(value)
                        sd[k] = scale[int(n.split("_")[-1]) % len(scale)]
            model = replace(model, prior_sd=sd)
        post = LinearPosterior(model, built.cov, rows, built.templates)
        b = shifts(post, {})["baseline"]
        result[name] = dict(points=len(rows), sigma=b["sigma"], offset=b["projection"])
        print(
            f"{name:44s} {len(rows):4d} points; sigma S8 {b['sigma']['S8']:.4f} Om"
            f" {b['sigma']['Omega_m']:.4f}; offset S8 {b['projection']['S8']:+.2f} Om"
            f" {b['projection']['Omega_m']:+.2f}",
            flush=True,
        )

    des, unions = (Built(out / f"model_{k}.npz") for k in ("des", "unions"))
    cut, ours = known["published"], known["5 shared"]["unions"]
    # DES's magnification widths (des_y6.yaml)
    slope = {"mag_slope": [0.016, 0.044, 0.032, 0.032]}
    tight = {"delta_z_G": 1e-4, "stretch_G": 1e-4}
    run("DES, six lens bins", des, cut)
    run("DES without lens bins 5 and 6", des, cut, drop=(4, 5))
    run("DES without lens bin 2 (as published)", des, cut, drop=(1,))
    run("UNIONS", unions, ours)
    run("UNIONS, DES's magnification widths", unions, ours, slope)
    run("UNIONS, lens redshifts known", unions, ours, tight)
    run("UNIONS, lens redshift errors doubled", unions, ours, twice(unions))
    (out / "departures.json").write_text(json.dumps(result, indent=1))


def twice(built):
    """Twice the widths of the lens redshift priors."""
    m = built.model
    return {
        n: 2 * sd
        for n, sd in zip(m.names, m.prior_sd)
        if n.startswith(("delta_z_G", "stretch_G"))
    }


# ---- the chain ------------------------------------------------------------------------
def chain(which, inputs, out, nonlinear=False, live=500, n_eff=3000, seed=1):
    """The posterior of the noiseless vector with the full model, where ``offsets`` has
    its linear approximation. Parameters with Gaussian priors that the vector is close to
    linear in (shear and redshift calibration, magnification) go into the covariance."""
    import jax
    import jax.numpy as jnp
    from nautilus import Prior, Sampler
    from scipy.stats import truncnorm

    from sp_validation.cloe.probe import build_model
    from sp_validation.linear_posterior import precision

    tag = f"{which}{'_nonlinear' if nonlinear else ''}"
    built = Built(out / f"model_{tag}.npz")
    m = built.model
    names = np.array(m.names)
    fold = np.isfinite(m.prior_sd) & ~np.char.startswith(names, "eta")
    free = np.flatnonzero(~fold)
    known = json.loads((out / "cuts.json").read_text())
    first = known["published"] if which == "des" else known["5 shared"]["unions"]
    first = {tuple(k.split(":")): i for k, i in first.items()}
    rows = built.rows(first, RMIN["nonlinear" if nonlinear else "linear"])
    width = m.jacobian[np.ix_(rows, np.flatnonzero(fold))] * m.prior_sd[fold]
    icov = jnp.asarray(
        precision(
            built.cov[np.ix_(rows, rows)] + width @ width.T, built.templates[rows]
        )
    )

    survey = load(which, inputs, nonlinear)
    sacc = survey.sacc_real(np.zeros((len(survey.real_blocks), 20)), cov=built.cov)
    probe = survey.probe(statistic="xi", xi_operator="angular")
    like = build_model(probe, EVERY, sacc, list(survey.priors), survey.fixed)
    assert tuple(like.names) == m.names
    data, start = jnp.asarray(m.model0[rows]), jnp.asarray(m.theta0)

    def one(x):
        theta = start.at[free].set(x)
        r = like.model(theta)[rows] - data
        return jnp.append(-0.5 * r @ icov @ r, like.derived(theta))

    batch = jax.jit(jax.vmap(one))
    calls = [0]

    def loglike(points):
        pad = -len(points) % 8
        x = np.concatenate([points, np.repeat(points[-1:], pad, axis=0)])
        y = np.concatenate([np.asarray(batch(c)) for c in x.reshape(-1, 8, len(free))])
        calls[0] += len(points)
        if calls[0] % 2000 < len(points):
            print(calls[0], "evaluations", flush=True)
        y = y[: len(points)]
        return np.where(np.isfinite(y[:, 0]), y[:, 0], -1e30), *y[:, 1:].T

    at_input = loglike(np.asarray(m.theta0)[None, free])[0][0]
    assert abs(at_input) < 1e-2, at_input
    prior = Prior()
    for k in free:
        lo, hi, mu, sd = (v[k] for v in (m.lo, m.hi, m.prior_mean, m.prior_sd))
        flat = np.isinf(sd)
        box = (lo, hi) if flat else truncnorm((lo - mu) / sd, (hi - mu) / sd, mu, sd)
        prior.add_parameter(m.names[k], dist=box)
    sampler = Sampler(
        prior,
        loglike,
        n_live=live,
        n_batch=64,
        vectorized=True,
        pass_dict=False,
        seed=seed,
        blobs_dtype=[(n, float) for n in m.derived_names],
    )
    sampler.run(n_eff=n_eff, discard_exploration=True, verbose=False)
    points, log_w, log_l, blobs = sampler.posterior(return_blobs=True)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    quoted = {"S8", "Omega_m", "sigma8"}
    derived = {n: np.asarray(blobs[n], float) for n in quoted}
    np.savez(
        out / f"chain_{tag}.npz",
        names=names[free],
        points=points,
        weights=w,
        log_l=log_l,
        **derived,
    )
    result = dict(points=len(rows), evaluations=calls[0], n_eff=float(1 / (w @ w)))
    for n, x0 in zip(m.derived_names, m.derived0):
        if n not in quoted:
            continue
        mean = float(w @ derived[n])
        sd = float(np.sqrt(w @ (derived[n] - mean) ** 2))
        result[n] = dict(input=float(x0), mean=mean, sd=sd, offset=(mean - x0) / sd)
    (out / f"chain_{tag}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "step", choices=("tables", "build", "cuts", "offsets", "departures", "chain")
    )
    p.add_argument("which", nargs="?", choices=("unions", "des"))
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nonlinear", action="store_true")
    p.add_argument("--reading", default="5 shared", choices=READINGS)
    a = p.parse_args()
    if a.step == "cuts":
        return cuts(a.out)
    if a.step == "offsets":
        return offsets(a.out, a.reading)
    if a.step == "departures":
        return departures(a.out)
    inputs = yaml.safe_load(a.inputs.read_text())
    if a.step == "tables":
        des_tables(Path(inputs["des"]["public"]), Path(inputs["des"]["tables"]))
    else:
        step = dict(build=build, chain=chain)[a.step]
        step(a.which, inputs, a.out, a.nonlinear)


if __name__ == "__main__":
    main()
