"""Population-resolved NLA 3x2pt Fisher / bias engine for UNIONS v2.0.0 x LSx v0.92.

Why a new engine: the PAH question needs source *samples* (a tomographic bin cut
into colour / PAH / size populations) that share a lensing kernel but carry
different intrinsic alignments, and many analysis models evaluated against many
IA truths.  Every IA amplitude A(z) is expanded on piecewise-linear hats in z, so
all GI / gI / II spectra are linear (II bilinear) in the hat coefficients: the
expensive CCL Limber integrals are done once per cosmology and every model /
truth / sample partition is then pure linear algebra.

Conventions follow ia_3x2pt_engine.py on sp_validation feat/3x2pt-theory-*:
Eisenstein-Hu + halofit, shear ell in [300, 1600], lens k_max 0.20 (gg) /
0.15 (gl) h/Mpc, gl pairs only for z_s > z_l + 0.05, Gaussian covariance
(no SSC here: absolute sigma(S8) is ~5% optimistic, ratios are not affected).
Synthetic data vectors only; no UNIONS shear is read.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyccl as ccl

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs" if (HERE / "inputs").is_dir() else HERE
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2
FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
Z0_IA = 0.62

FID_COSMO = {"S8": 0.811, "Omega_m": 0.315, "h": 0.67, "n_s": 0.96, "Omega_b": 0.049}
COSMO_KEYS = ("S8", "Omega_m", "h", "n_s", "Omega_b")
COSMO_PRIOR = {"S8": 0.5, "Omega_m": 0.15, "h": (0.91 - 0.40) / math.sqrt(12.0),
               "n_s": 0.042, "Omega_b": 0.00055 / 0.67**2}
COSMO_STEP = {"S8": 0.01, "Omega_m": 0.01, "h": 0.02, "n_s": 0.02, "Omega_b": 0.002}
DZ_STEP = 0.005

ZF = np.linspace(0.0, 3.0, 601)
ZK = np.round(np.arange(0.0, 2.51, 0.1), 3)  # IA hat knots
DZK = 0.1


def hat(k: int, z: np.ndarray = ZF) -> np.ndarray:
    return np.clip(1.0 - np.abs(z - ZK[k]) / DZK, 0.0, None)


def _norm(z, n):
    n = np.clip(n, 0.0, None)
    return n / np.trapezoid(n, z)


def _shift(n, dz):
    if dz == 0.0:
        return n
    return _norm(ZF, np.interp(ZF - dz, ZF, n, left=0.0, right=0.0))


# ----------------------------------------------------------------------------- inputs
def load_inputs(area_deg2: float = 4099.28):
    src_tab = np.loadtxt(INPUTS / "nz_tomo.txt")
    surv = json.loads((INPUTS / "survey_tomo.json").read_text())["samples"]
    err = json.loads((INPUTS / "nz_mean_errors.json").read_text())
    sig = np.array(err["sigma"])
    dz_cov = np.outer(sig, sig) * np.array(err["corr"])
    sources = []
    for j in range(4):
        s = surv[f"bin{j+1}"]
        nz = _norm(ZF, np.interp(ZF, src_tab[:, 0], src_tab[:, j + 1], right=0.0))
        sources.append(dict(name=f"S{j+1}", nz=nz, z_mean=float(np.trapezoid(ZF * nz, ZF)),
                            n_eff=float(s["n_eff"]), sigma_e=float(s["sigma_e_per_component"])))
    lens_tab = np.loadtxt(INPUTS / "nz_lens_lsx_v092.txt")
    lb = json.loads((INPUTS / "lens_bins_lsx_v092.json").read_text())["bins"]
    lenses = []
    for i in range(5):
        b = lb[f"L{i+1}"]
        nz = _norm(ZF, np.interp(ZF, lens_tab[:, 0], lens_tab[:, i + 1], right=0.0))
        lenses.append(dict(name=f"L{i+1}", nz=nz, z_mean=float(np.trapezoid(ZF * nz, ZF)),
                           n_eff=float(b["weighted_density_arcmin2"]),
                           bias=float(b["bias"]["wtheta_linear"][0]),
                           dz_sigma=float(b["mean_z_clustering"][1]), mag_s=0.4))
    return dict(sources=sources, lenses=lenses, src_dz_cov=dz_cov, area_deg2=area_deg2)


def cosmology(p: dict) -> ccl.Cosmology:
    om, s8 = p["Omega_m"], p["S8"]
    return ccl.Cosmology(Omega_c=om - p["Omega_b"], Omega_b=p["Omega_b"], h=p["h"],
                         n_s=p["n_s"], sigma8=s8 / math.sqrt(om / 0.3),
                         transfer_function="eisenstein_hu", matter_power_spectrum="halofit")


# ----------------------------------------------------------------------------- basis
class Basis:
    """Memoised Limber pieces.  key = (cosmo tuple, lens dz tuple, source dz tuple)."""

    def __init__(self, inp, edges=None):
        self.edges = np.geomspace(20.0, 2000.0, 25) if edges is None else edges
        self.inp, self.ell = inp, np.sqrt(self.edges[:-1] * self.edges[1:])
        self._cl: dict = {}
        self._cosmo: dict = {}
        # which IA hats each source bin can see
        self.src_hats = []
        for s in inp["sources"]:
            w = np.array([np.trapezoid(s["nz"] * hat(k), ZF) for k in range(len(ZK))])
            self.src_hats.append(np.where(w > 1e-5)[0])

    def _c(self, cp):
        key = tuple(round(cp[k], 8) for k in COSMO_KEYS)
        if key not in self._cosmo:
            self._cosmo[key] = cosmology(cp)
        return key, self._cosmo[key]

    def _tracer(self, cosmo, kind, nz, k=None, s=0.4):
        if kind == "G":
            return ccl.WeakLensingTracer(cosmo, dndz=(ZF, nz))
        if kind == "I":
            return ccl.WeakLensingTracer(cosmo, dndz=(ZF, nz), has_shear=False,
                                         ia_bias=(ZF, hat(k)), use_A_ia=True)
        if kind == "d":
            return ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(ZF, nz), bias=(ZF, np.ones_like(ZF)))
        if kind == "m":
            return ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(ZF, nz), bias=None,
                                          mag_bias=(ZF, np.full_like(ZF, s)))
        raise ValueError(kind)

    def cl(self, cp, a, b):
        """a, b = (kind, 'L'|'S', bin, dz, hat-or-None)."""
        ck, cosmo = self._c(cp)
        key = (ck, a, b)
        if key not in self._cl:
            def mk(t):
                kind, side, i, dz, k = t
                src = self.inp["lenses"][i] if side == "L" else self.inp["sources"][i]
                return self._tracer(cosmo, kind, _shift(src["nz"], dz), k, src.get("mag_s", 0.4))
            self._cl[key] = ccl.angular_cl(cosmo, mk(a), mk(b), self.ell)
        return self._cl[key]

    def pieces(self, cp, ldz, sdz):
        """All Limber pieces needed for assembly at one (cosmo, dz) point."""
        L, S = self.inp["lenses"], self.inp["sources"]
        nk = len(ZK)
        nE = len(self.ell)
        P = {}
        P["dd"] = [self.cl(cp, ("d", "L", i, ldz[i], None), ("d", "L", i, ldz[i], None)) for i in range(len(L))]
        P["dm"] = [self.cl(cp, ("d", "L", i, ldz[i], None), ("m", "L", i, ldz[i], None)) for i in range(len(L))]
        P["mm"] = [self.cl(cp, ("m", "L", i, ldz[i], None), ("m", "L", i, ldz[i], None)) for i in range(len(L))]
        P["dG"] = np.zeros((len(L), len(S), nE)); P["mG"] = np.zeros_like(P["dG"])
        P["dI"] = np.zeros((len(L), len(S), nk, nE)); P["mI"] = np.zeros_like(P["dI"])
        for i in range(len(L)):
            for j in range(len(S)):
                tl = lambda kd: (kd, "L", i, ldz[i], None)
                ts = ("G", "S", j, sdz[j], None)
                P["dG"][i, j] = self.cl(cp, tl("d"), ts)
                P["mG"][i, j] = self.cl(cp, tl("m"), ts)
                for k in self.src_hats[j]:
                    ti = ("I", "S", j, sdz[j], int(k))
                    P["dI"][i, j, k] = self.cl(cp, tl("d"), ti)
                    P["mI"][i, j, k] = self.cl(cp, tl("m"), ti)
        P["GG"] = np.zeros((len(S), len(S), nE))
        P["GI"] = np.zeros((len(S), len(S), nk, nE))  # [j, j', k] = C(G_j, I_j' hat k)
        P["II"] = np.zeros((len(S), len(S), nk, nk, nE))
        for j in range(len(S)):
            for jp in range(len(S)):
                if jp >= j:
                    c = self.cl(cp, ("G", "S", j, sdz[j], None), ("G", "S", jp, sdz[jp], None))
                    P["GG"][j, jp] = P["GG"][jp, j] = c
                for k in self.src_hats[jp]:
                    P["GI"][j, jp, k] = self.cl(cp, ("G", "S", j, sdz[j], None), ("I", "S", jp, sdz[jp], int(k)))
        for j in range(len(S)):
            for jp in range(j, len(S)):
                for k in self.src_hats[j]:
                    for kp in self.src_hats[jp]:
                        if abs(int(k) - int(kp)) > 1:
                            continue
                        a = ("I", "S", j, sdz[j], int(k)); b = ("I", "S", jp, sdz[jp], int(kp))
                        c = self.cl(cp, a, b)
                        P["II"][j, jp, k, kp] = c
                        P["II"][jp, j, kp, k] = c
        return P


# ----------------------------------------------------------------------------- samples
POPS = ("E", "D", "Bs", "Bl")  # true red ellipticals, dusty PAH-strong red discs, small blue, large blue


@dataclass
class SourceSample:
    name: str
    bin: int
    frac: float               # fraction of the bin's shear weight
    comp: dict                # true composition {pop: weight}, sums to 1
    label: str                # population label the analysis sees (keys model IA)


@dataclass
class LensSample:
    name: str
    bin: int
    frac: float
    bias_scale: float = 1.0


@dataclass
class Config:
    name: str
    sources: list
    lenses: list
    families: tuple = ("gg", "gl", "ll")
    shear_ell: tuple = (300.0, 1600.0)
    kmax_gg: float = 0.20
    kmax_gl: float = 0.15
    lens_ell_min: float = 20.0
    gl_margin: float = 0.05


class Survey:
    """Data-vector layout, assembly, covariance for one sample partition."""

    def __init__(self, inp, basis: Basis, cfg: Config):
        self.inp, self.B, self.cfg = inp, basis, cfg
        ell = basis.ell
        cf = cosmology(FID_COSMO)
        h = FID_COSMO["h"]
        L, S = inp["lenses"], inp["sources"]
        chi = [float(ccl.comoving_radial_distance(cf, 1 / (1 + l["z_mean"]))) for l in L]
        pairs, masks = [], []
        if "gg" in cfg.families:
            for a, la in enumerate(cfg.lenses):
                for b in range(a, len(cfg.lenses)):
                    lb_ = cfg.lenses[b]
                    if lb_.bin != la.bin:
                        continue
                    m = (ell >= cfg.lens_ell_min) & (ell <= cfg.kmax_gg * h * chi[la.bin])
                    pairs.append(("gg", a, b)); masks.append(m)
        if "gl" in cfg.families:
            for a, la in enumerate(cfg.lenses):
                m = (ell >= cfg.lens_ell_min) & (ell <= cfg.kmax_gl * h * chi[la.bin])
                for s, ss in enumerate(cfg.sources):
                    if S[ss.bin]["z_mean"] <= L[la.bin]["z_mean"] + cfg.gl_margin:
                        continue
                    pairs.append(("gl", a, s)); masks.append(m)
        if "ll" in cfg.families:
            m = (ell >= cfg.shear_ell[0]) & (ell <= cfg.shear_ell[1])
            for s in range(len(cfg.sources)):
                for t in range(s, len(cfg.sources)):
                    pairs.append(("ll", s, t)); masks.append(m)
        self.pairs, self.masks = pairs, masks
        self.n = int(sum(m.sum() for m in masks))

    # IA coefficient vector per source sample, from a population-amplitude function
    def ia_coeffs(self, amp) -> np.ndarray:
        """amp(sample, z_knots) -> A on ZK.  Returns [n_samples, n_knots]."""
        return np.array([amp(s, ZK) for s in self.cfg.sources])

    def assemble(self, P, a, nuis) -> np.ndarray:
        """P: pieces; a: [n_src_samples, nk] IA coefficients; nuis: dict b (lens bins), m (src bins)."""
        L, S = self.cfg.lenses, self.cfg.sources
        b = nuis["b"]
        m = nuis["m"]
        out = []
        for (kind, x, y), msk in zip(self.pairs, self.masks):
            if kind == "gg":
                i = L[x].bin
                c = b[x] * b[y] * P["dd"][i] + (b[x] + b[y]) * P["dm"][i] + P["mm"][i]
            elif kind == "gl":
                i, j = L[x].bin, S[y].bin
                ia = a[y] @ (b[x] * P["dI"][i, j] + P["mI"][i, j])
                c = (1 + m[j]) * (b[x] * P["dG"][i, j] + P["mG"][i, j] + ia)
            else:
                j, jp = S[x].bin, S[y].bin
                c = P["GG"][j, jp] + a[y] @ P["GI"][j, jp] + a[x] @ P["GI"][jp, j] \
                    + np.einsum("k,q,kqe->e", a[x], a[y], P["II"][j, jp])
                c = (1 + m[j]) * (1 + m[jp]) * c
            out.append(c[msk])
        return np.concatenate(out)

    def covariance(self, P, a, nuis) -> np.ndarray:
        """Gaussian covariance with per-sample shot / shape noise (full spectra incl. IA)."""
        L, S = self.cfg.lenses, self.cfg.sources
        inp = self.inp
        ell = self.B.ell
        edges = self.B.edges
        fsky = inp["area_deg2"] / FULL_SKY_DEG2
        nmodes = (2 * ell + 1) * np.diff(edges) * fsky
        b = nuis["b"]
        nl_g = [1.0 / (inp["lenses"][l.bin]["n_eff"] * l.frac * ARCMIN2_PER_SR) for l in L]
        nl_s = [inp["sources"][s.bin]["sigma_e"] ** 2 / (inp["sources"][s.bin]["n_eff"] * s.frac * ARCMIN2_PER_SR) for s in S]

        def cl(f1, f2):
            (k1, x), (k2, y) = f1, f2
            if k1 == "g" and k2 == "g":
                i, ip = L[x].bin, L[y].bin
                if i != ip:
                    return np.zeros_like(ell)  # thin LSx bins: cross-bin gg neglected (as in the reference engine)
                c = b[x] * b[y] * P["dd"][i] + (b[x] + b[y]) * P["dm"][i] + P["mm"][i]
                return c + (nl_g[x] if x == y else 0.0)
            if k1 == "l" and k2 == "l":
                j, jp = S[x].bin, S[y].bin
                c = P["GG"][j, jp] + a[y] @ P["GI"][j, jp] + a[x] @ P["GI"][jp, j] \
                    + np.einsum("k,q,kqe->e", a[x], a[y], P["II"][j, jp])
                return c + (nl_s[x] if x == y else 0.0)
            if k1 == "l":
                x, y = y, x
            i, j = L[x].bin, S[y].bin
            return b[x] * P["dG"][i, j] + P["mG"][i, j] + a[y] @ (b[x] * P["dI"][i, j] + P["mI"][i, j])

        def fields(p):
            kind, x, y = p
            return {"gg": (("g", x), ("g", y)), "gl": (("g", x), ("l", y)), "ll": (("l", x), ("l", y))}[kind]

        memo = {}

        def C(f1, f2):
            k = (f1, f2)
            if k not in memo:
                memo[k] = cl(f1, f2)
            return memo[k]

        cov = np.zeros((self.n, self.n))
        offs = np.cumsum([0] + [int(m.sum()) for m in self.masks])
        for A, (pa, ma) in enumerate(zip(self.pairs, self.masks)):
            a1, a2 = fields(pa)
            ia = np.where(ma)[0]
            for Bq in range(A, len(self.pairs)):
                pb, mb = self.pairs[Bq], self.masks[Bq]
                b1, b2 = fields(pb)
                ib = np.where(mb)[0]
                com, xa, xb = np.intersect1d(ia, ib, return_indices=True)
                if len(com) == 0:
                    continue
                v = (C(a1, b1)[com] * C(a2, b2)[com] + C(a1, b2)[com] * C(a2, b1)[com]) / nmodes[com]
                blk = np.zeros((len(ia), len(ib)))
                blk[xa, xb] = v
                cov[offs[A]:offs[A + 1], offs[Bq]:offs[Bq + 1]] = blk
                if Bq != A:
                    cov[offs[Bq]:offs[Bq + 1], offs[A]:offs[A + 1]] = blk.T
        return cov


# ----------------------------------------------------------------------------- analysis model
@dataclass
class IAModel:
    """Analysis-side IA parametrisation.

    params: ordered list of (name, fiducial, prior_sigma or None)
    amp(sample, z, theta_dict) -> model A(z) for that sample
    """
    name: str
    params: list
    amp: object
    note: str = ""


def nla_z(A, eta, z):
    return A * ((1 + z) / (1 + Z0_IA)) ** eta


def cheb1(c0, c1, z, zr=(0.1, 1.4)):
    u = np.clip(2 * (z - zr[0]) / (zr[1] - zr[0]) - 1, -1, 1)
    return c0 + c1 * u


class Forecast:
    """Fisher + linearised-bias machinery for one Survey / partition."""

    def __init__(self, inp, basis, survey: Survey):
        self.inp, self.B, self.sv = inp, basis, survey
        nl, ns = len(inp["lenses"]), len(inp["sources"])
        self.ldz0, self.sdz0 = [0.0] * nl, [0.0] * ns
        self.P0 = basis.pieces(FID_COSMO, self.ldz0, self.sdz0)
        self.nuis0 = {"b": [inp["lenses"][l.bin]["bias"] * l.bias_scale for l in survey.cfg.lenses], "m": [0.0] * ns}
        # pieces at shifted cosmology / dz for derivatives (shared memo in Basis)
        self.Pd = {}
        for k in COSMO_KEYS:
            for sgn in (+1, -1):
                cp = dict(FID_COSMO); cp[k] += sgn * COSMO_STEP[k]
                self.Pd[(k, sgn)] = basis.pieces(cp, self.ldz0, self.sdz0)
        for i in range(nl):
            for sgn in (+1, -1):
                l = list(self.ldz0); l[i] = sgn * DZ_STEP
                self.Pd[(f"dzl{i}", sgn)] = basis.pieces(FID_COSMO, l, self.sdz0)
        for j in range(ns):
            for sgn in (+1, -1):
                s = list(self.sdz0); s[j] = sgn * DZ_STEP
                self.Pd[(f"dzs{j}", sgn)] = basis.pieces(FID_COSMO, self.ldz0, s)

    # ---- nuisance parameter list (shared by all models)
    def nuisance_params(self):
        inp = self.inp
        ps = [(k, FID_COSMO[k], COSMO_PRIOR[k]) for k in COSMO_KEYS]
        ps += [(f"b{a}", self.nuis0["b"][a], 10.0) for a in range(len(self.sv.cfg.lenses))]  # effectively free; keeps shear-only invertible
        ps += [(f"dzl{i}", 0.0, l["dz_sigma"]) for i, l in enumerate(inp["lenses"])]
        ps += [(f"dzs{j}", 0.0, None) for j in range(len(inp["sources"]))]  # correlated prior added below
        ps += [(f"m{j}", 0.0, 0.01) for j in range(len(inp["sources"]))]
        return ps

    def data(self, a, nuis=None, P=None):
        return self.sv.assemble(P or self.P0, a, nuis or self.nuis0)

    def jacobian(self, model: IAModel, theta_ia: dict):
        """d(data)/d(param) at fiducial cosmology / nuisances and given IA point."""
        sv = self.sv
        a = sv.ia_coeffs(lambda s, z: model.amp(s, z, theta_ia))
        cols, names = [], []
        for name, _, _ in self.nuisance_params():
            if name in COSMO_KEYS or name.startswith("dz"):
                step = COSMO_STEP.get(name, DZ_STEP)
                dp = sv.assemble(self.Pd[(name, 1)], a, self.nuis0)
                dm = sv.assemble(self.Pd[(name, -1)], a, self.nuis0)
                cols.append((dp - dm) / (2 * step))
            elif name.startswith("b"):
                i = int(name[1:]); h = 0.01
                up = {"b": list(self.nuis0["b"]), "m": self.nuis0["m"]}; up["b"][i] += h
                dn = {"b": list(self.nuis0["b"]), "m": self.nuis0["m"]}; dn["b"][i] -= h
                cols.append((sv.assemble(self.P0, a, up) - sv.assemble(self.P0, a, dn)) / (2 * h))
            elif name.startswith("m"):
                j = int(name[1:]); h = 0.01
                up = {"b": self.nuis0["b"], "m": list(self.nuis0["m"])}; up["m"][j] += h
                dn = {"b": self.nuis0["b"], "m": list(self.nuis0["m"])}; dn["m"][j] -= h
                cols.append((sv.assemble(self.P0, a, up) - sv.assemble(self.P0, a, dn)) / (2 * h))
            names.append(name)
        for name, fid, _ in model.params:
            h = 0.02 if "eta" not in name else 0.05
            tp, tm = dict(theta_ia), dict(theta_ia)
            tp[name] += h; tm[name] -= h
            ap = sv.ia_coeffs(lambda s, z: model.amp(s, z, tp))
            am = sv.ia_coeffs(lambda s, z: model.amp(s, z, tm))
            cols.append((self.data(ap) - self.data(am)) / (2 * h))
            names.append(name)
        return np.array(cols).T, names

    def prior_matrix(self, model: IAModel, names):
        n = len(names)
        Fp = np.zeros((n, n))
        allp = {p[0]: p for p in self.nuisance_params()}
        allp.update({p[0]: p for p in model.params})
        for i, nm in enumerate(names):
            sig = allp[nm][2]
            if sig is not None:
                Fp[i, i] += 1 / sig**2
        idx = [names.index(f"dzs{j}") for j in range(len(self.inp["sources"]))]
        Fp[np.ix_(idx, idx)] += np.linalg.inv(self.inp["src_dz_cov"])
        return Fp

    def run(self, model: IAModel, truth_a: np.ndarray, cov=None, n_iter=6):
        """Fisher errors and Gauss-Newton best fit of `model` to a noiseless truth vector.

        Cosmology / nuisances enter linearly (Fisher response); IA parameters are
        iterated exactly (II is quadratic), re-linearising each step.  Priors are
        centred on the model fiducial values, so a prior that disagrees with the
        truth produces bias, as it would in a real fit.
        """
        sv = self.sv
        d_true = self.data(truth_a)
        if cov is None:
            cov = sv.covariance(self.P0, truth_a, self.nuis0)
        icov = np.linalg.inv(cov)
        theta = {nm: f for nm, f, _ in model.params}
        shift_lin = None
        for _ in range(n_iter):
            J, names = self.jacobian(model, theta)
            Fp = self.prior_matrix(model, names)
            F = J.T @ icov @ J + Fp
            a_mod = sv.ia_coeffs(lambda s, z: model.amp(s, z, theta))
            cur = np.zeros(len(names))
            if shift_lin is not None:
                cur[: len(names) - len(model.params)] = shift_lin
            cur[len(names) - len(model.params):] = [theta[n] - f for n, f, _ in model.params]
            r = d_true - (self.data(a_mod) + J[:, : len(names) - len(model.params)] @ cur[: len(names) - len(model.params)])
            step = np.linalg.solve(F, J.T @ icov @ r - Fp @ cur)
            cur = cur + step
            shift_lin = cur[: len(names) - len(model.params)]
            theta = {n: f + cur[len(names) - len(model.params) + k] for k, (n, f, _) in enumerate(model.params)}
            if np.max(np.abs(step[len(names) - len(model.params):])) < 1e-4:
                break
        Finv = np.linalg.inv(F)
        sig = np.sqrt(np.diag(Finv))
        a_mod = sv.ia_coeffs(lambda s, z: model.amp(s, z, theta))
        resid = d_true - (self.data(a_mod) + J[:, : len(names) - len(model.params)] @ shift_lin)
        chi2 = float(resid @ icov @ resid)
        out = dict(names=names, sigma=dict(zip(names, sig.tolist())), shift=dict(zip(names, cur.tolist())),
                   chi2=chi2, n_data=sv.n, theta_ia=theta, F=F, Finv=Finv)
        iS8 = names.index("S8")
        out["sigma_S8"] = float(sig[iS8])
        out["bias_S8_sigma"] = float(cur[iS8] / sig[iS8])
        iOm = names.index("Omega_m")
        out["bias_Om_sigma"] = float(cur[iOm] / sig[iOm])
        return out
