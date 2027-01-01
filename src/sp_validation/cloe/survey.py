"""A harmonic 3x2pt survey: tracers, n(z), densities, noise, footprints, bands,
input cosmology, priors and scale cuts, read from one recipe YAML.

The recipe (``papers/tomographic/3x2pt/config/unions_v2_lsx.yaml`` is UNIONS v2
sources with LSx lenses) names each input with its source, its paths through
:mod:`sp_validation.data_roots`. The sources' ``release`` names the entry of
``releases`` that holds what changes with the shapes: ``nz``, ``survey``, ``footprint``
and ``shear_bias``, each of which the ``sources`` block can also give itself. n(z) is on its
nodes (linear between them), ``n_eff`` and ``sigma_e`` per component from
``survey_tomo.json``, and the binary footprint, averaged onto ``nside`` as a
coverage fraction. Lenses are given by their total count, area, linear biases
and relative counts per bin. Their n(z) is the table ``nz`` (redshift, then one
column per bin, as the sources' table) or, without one, a top hat in estimated
redshift between ``edges`` times ``dN/dz ∝ z^2 exp[-(z/z0)^1.5]``, smoothed by
a Gaussian scatter ``sigma_z (1 + z)``. Their footprint is the coverage map ``footprint``,
or a coverage of the source footprint built from the sample's ``randoms``
(:meth:`Survey.lens_footprint`) or, without either, the source footprint above
the galactic latitude that leaves ``area_deg2``. With randoms, ``regions`` gives each bin's density in each
imaging region of the randoms' ``region`` column (:attr:`Survey.lens_regions`)
over its mean, a step the mock lenses carry, and ``region_weights: true`` has
the estimator take it out (:func:`sp_validation.measure_3x2pt.region_weights`).
``mock`` configures the catalogue mocks
(:mod:`sp_validation.mocks.threextwopt`). ``covariance`` holds the matrix's
``terms`` (:attr:`Survey.terms`), the point it is evaluated ``at``
(:attr:`Survey.covariance_point`), the clustering ``weights`` difference
(:func:`sp_validation.cloe.covariance.weights_term`), and ``lens_noise``,
each lens bin's N sum w^2 / (sum w)^2 (1 by default).

``models`` holds named variations of the recipe (:meth:`Survey.model`): the ``probe``
options, ``priors`` and ``fixed`` of another way to fit the same vector. One that
``extends`` another holds only what differs from it.

``lmax`` is the band limit of the harmonic bandpowers and, unless ``theta.lmax``
gives it another, of the real-space covariance. ``lenses.w_correction`` and
``lenses.cl_correction`` are tables (separation in arcmin or ell, then one column per
lens bin) that the estimator adds to each bin's clustering: what the weights that
clean the lens density took out of it, calibrated on mocks.

The input point is ``cosmology`` with the lenses' ``bias`` and ``mag_slope``
(one, or one per bin) and, zero where the recipe has none, ``delta_z`` of
lenses and sources and ``m`` of the sources, per bin. :meth:`Survey.at` is the
same survey at another input, :attr:`Survey.truth` the input by the
likelihood's parameter names; the mocks carry all of it.

Fields are ordered lenses then sources, ``g0..g4, l0..l3``, and spectra are the
upper triangle of that order (:attr:`Survey.pairs`).
"""

import copy
import json
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .. import recipe_3x2pt, sacc_io
from ..data_roots import load_yaml, localise

ARCMIN2_PER_SR = (180 * 60 / np.pi) ** 2
SR_TO_DEG2 = (180 / np.pi) ** 2


@dataclass
class Survey:
    recipe: dict

    @classmethod
    def load(cls, path, model=None, **sources):
        """The recipe at ``path``, in its variation ``model`` (:meth:`model`) if one is
        named; ``sources`` (``nz``, ``survey``,
        ``footprint``) name those files in place of the recipe's paths. A
        relative path to the n(z) of the lenses or of a release, or to ``nz_modes``,
        starts at the recipe's directory. A
        recipe with ``base``, another recipe beside it, holds only what differs."""
        recipe = recipe_3x2pt.load_recipe(
            path,
            model,
            sources=sources,
            load_yaml=load_yaml,
            localise=localise,
        )
        return cls(recipe)

    def __getitem__(self, key):
        if key == "sources":
            return recipe_3x2pt.resolve_sources(self.recipe)
        return self.recipe[key]

    # ---- tracers ---------------------------------------------------------- #
    @property
    def n_lens(self):
        return len(self["lenses"]["bias"])

    @cached_property
    def n_source(self):
        return len(self.source_survey)

    @property
    def fields(self):
        """``g<i>`` (lens bins) then ``l<i>`` (source bins)."""
        return [f"g{i}" for i in range(self.n_lens)] + [
            f"l{i}" for i in range(self.n_source)
        ]

    @property
    def pairs(self):
        """Every pair of :attr:`fields`, upper triangle in field order."""
        f = self.fields
        return [(f[i], f[j]) for i in range(len(f)) for j in range(i, len(f))]

    @staticmethod
    def label(field):
        """The theory's tracer label: ``g2 -> G2``, ``l0 -> L0``."""
        return {"g": "G", "l": "L"}[field[0]] + field[1:]

    @staticmethod
    def sacc_name(field):
        """The SACC tracer name: ``g2 -> lens_2``, ``l0 -> source_0``."""
        i = int(field[1:])
        return sacc_io.lens_name(i) if field[0] == "g" else sacc_io.source_name(i)

    # ---- n(z) ------------------------------------------------------------- #
    @cached_property
    def z(self):
        lo, hi, step = self["z_grid"]
        return np.arange(lo, hi + step / 2, step)

    @cached_property
    def nz(self):
        """{field: n(z) on :attr:`z`}, each normalised (trapezoid)."""
        from scipy.special import erf

        z, lens = self.z, self["lenses"]
        out = {}
        def _interp_nz(table, col, label):
            if not np.all(np.isfinite(table[:, [0, col]])):
                raise ValueError(f"n(z) table for {label} contains non-finite values")
            z_tab, n_tab = table[:, 0], table[:, col]
            tol = 1e-6 * float(np.max(np.abs(n_tab)))
            if (z[0] < z_tab[0] - 1e-6 and n_tab[0] > tol) or (
                z[-1] > z_tab[-1] + 1e-6 and n_tab[-1] > tol
            ):
                raise ValueError(
                    f"n(z) table for {label} covers [{z_tab[0]}, {z_tab[-1]}] with "
                    f"nonzero boundary value outside z_grid [{z[0]}, {z[-1]}]"
                )
            return np.interp(z, z_tab, n_tab, left=0.0, right=0.0)

        if "nz" in lens:
            table = np.loadtxt(lens["nz"])
            for i in range(self.n_lens):
                out[f"g{i}"] = _interp_nz(table, i + 1, f"g{i}")
        else:
            edges = lens["edges"]
            width = lens["sigma_z"] * (1 + z) * np.sqrt(2)
            for i in range(self.n_lens):
                top = erf((edges[i + 1] - z) / width) - erf((edges[i] - z) / width)
                out[f"g{i}"] = self.dndz(z) * 0.5 * top
        table = np.loadtxt(self["sources"]["nz"])
        for i in range(self.n_source):
            out[f"l{i}"] = _interp_nz(table, i + 1, f"l{i}")
        normalised = {}
        for k, v in out.items():
            pos = np.maximum(v, 0)
            norm = float(np.trapezoid(pos, z))
            if not (norm > 0 and np.isfinite(norm)):
                raise ValueError(
                    f"n(z) for {k} has non-positive or non-finite integral ({norm})"
                )
            normalised[k] = pos / norm
        return normalised

    def dndz(self, z):
        """The lenses' redshift distribution before binning, unnormalised."""
        return z**2 * np.exp(-((z / self["lenses"]["dndz_z0"]) ** 1.5))

    # ---- densities and noise ---------------------------------------------- #
    @cached_property
    def source_survey(self):
        samples = json.loads(Path(self["sources"]["survey"]).read_text())["samples"]
        return [samples[f"bin{i + 1}"] for i in range(len(samples))]

    @property
    def n_eff(self):
        """Source effective densities, arcmin^-2."""
        return np.array([b["n_eff"] for b in self.source_survey])

    @property
    def sigma_e(self):
        """Source shape noise per component."""
        return np.array([b["sigma_e_per_component"] for b in self.source_survey])

    @property
    def lens_density(self):
        """Lens densities per bin, arcmin^-2."""
        lens = self["lenses"]
        frac = np.asarray(lens["fractions"], float)
        return lens["count"] * frac / frac.sum() / lens["area_deg2"] / 3600

    def density(self, field):
        """Density of ``field`` per steradian."""
        i = int(field[1:])
        n = self.lens_density[i] if field[0] == "g" else self.n_eff[i]
        return n * ARCMIN2_PER_SR

    def variance(self, field):
        """Per-object variance: ``covariance.lens_noise`` (1 by default) for counts,
        sigma_e^2 per shear component."""
        i = int(field[1:])
        if field[0] == "g":
            return self.recipe.get("covariance", {}).get("lens_noise", {i: 1.0})[i]
        return self.sigma_e[i] ** 2

    # ---- footprints ------------------------------------------------------- #
    def lens_footprint(self):
        """The lenses' coverage at the source footprint's resolution.

        With ``footprint``, a coverage map of the lenses, it is that map.
        With ``randoms`` (an npz of ``ra``, ``dec`` and ``density`` per deg²)
        and ``coverage: [k, j]``, a source-footprint pixel is covered where its
        nside-k pixel holds a random, by the randoms' density over the
        expected in the covered part of its nside-j pixel: the sample's
        exclusions down to nside k, and the share lost to holes smaller than
        that, averaged at nside j where the randoms' shot noise is small. The
        map sums to the area of the randoms inside the source footprint. Without either it is the binary source
        footprint above the galactic latitude that leaves ``area_deg2``."""
        import healpy as hp

        source = hp.read_map(self["sources"]["footprint"], dtype=np.float32) > 0
        nside = hp.npix2nside(len(source))
        lens = self["lenses"]
        if "footprint" in lens:
            return hp.ud_grade(hp.read_map(lens["footprint"], dtype=np.float32), nside)
        inside = np.flatnonzero(source)
        out = np.zeros(len(source), dtype=np.float32)
        if "randoms" in lens:
            r = np.load(lens["randoms"])
            ra, dec = r["ra"], r["dec"]
            here = source[hp.ang2pix(nside, ra, dec, lonlat=True)]
            if not np.any(here):
                raise ValueError("no lens randoms fall inside the source footprint")
            ra, dec = ra[here], dec[here]
            nest = hp.ring2nest(nside, inside)

            def parent(k):
                return hp.nest2ring(k, nest // (nside // k) ** 2)

            def counts(k):
                return np.bincount(
                    hp.ang2pix(k, ra, dec, lonlat=True), minlength=12 * k**2
                )

            k, j = lens["coverage"]
            covered = counts(k)[parent(k)] > 0
            coarse = parent(j)[covered]
            area = np.bincount(coarse, minlength=12 * j**2) * hp.nside2pixarea(
                nside, degrees=True
            )
            out[inside[covered]] = counts(j)[coarse] / (r["density"] * area[coarse])
            return out
        suspicious = sorted(
            {"lens_footprint", "mask", "lens_mask", "random"} & set(lens)
        )
        if suspicious:
            raise ValueError(
                f"lenses has neither 'footprint' nor 'randoms', found {suspicious}"
            )
        warnings.warn(
            "lenses has neither 'footprint' nor 'randoms'; falling back to "
            "synthetic galactic-latitude cut",
            UserWarning,
            stacklevel=2,
        )
        theta, phi = hp.pix2ang(nside, inside)
        theta_g, _ = hp.Rotator(coord=["C", "G"])(theta, phi)
        b = np.abs(90 - np.degrees(theta_g))
        pixel = hp.nside2pixarea(nside, degrees=True)
        cut = next(
            c
            for c in np.arange(10, 60, 0.25)
            if np.sum(b > c) * pixel <= self["lenses"]["area_deg2"]
        )
        out[inside[b > cut]] = 1
        return out

    @cached_property
    def lens_regions(self):
        """The imaging region of each nside-k pixel (k the first ``coverage``
        nside, RING): the ``region`` most of the sample's randoms there carry,
        -1 where there are none. Every pixel of :meth:`lens_footprint` has
        one."""
        import healpy as hp

        r = np.load(self["lenses"]["randoms"])
        k = self["lenses"]["coverage"][0]
        n = int(r["region"].max()) + 1
        pix = hp.ang2pix(k, r["ra"], r["dec"], lonlat=True)
        counts = np.bincount(pix * n + r["region"], minlength=12 * k**2 * n)
        counts = counts.reshape(-1, n)
        return np.where(counts.sum(1) > 0, counts.argmax(1), -1)

    def masks(self, nside=None):
        """{"g": lens, "l": source} coverage-fraction maps at ``nside`` (the
        recipe's by default)."""
        import healpy as hp

        nside = nside or self["nside"]
        source = hp.read_map(self["sources"]["footprint"], dtype=np.float32)
        return {
            "g": hp.ud_grade(self.lens_footprint(), nside).astype(float),
            "l": hp.ud_grade(source, nside).astype(float),
        }

    # ---- bands ------------------------------------------------------------ #
    @cached_property
    def edges(self):
        """Band edges: ``n`` bands uniform in sqrt(ell), ``ell_min..ell_max``."""
        b = self["bands"]
        root = np.linspace(np.sqrt(b["ell_min"]), np.sqrt(b["ell_max"]), b["n"] + 1)
        return np.round(root**2).astype(int)

    @cached_property
    def binning(self):
        """(n_band, lmax + 1): band i averages ell in [edge_i, edge_i+1) over 2l+1."""
        e, ell = self.edges, np.arange(self["lmax"] + 1)
        out = np.zeros((len(e) - 1, len(ell)))
        for i in range(len(e) - 1):
            s = slice(e[i], e[i + 1])
            denom = np.sum(2 * ell[s] + 1)
            if denom <= 0:
                raise ValueError(f"empty multipole band {i}: [{e[i]}, {e[i + 1]})")
            out[i, s] = (2 * ell[s] + 1) / denom
        return out

    @property
    def real_lmax(self):
        """Band limit of the real-space covariance: ``theta.lmax``, or ``lmax``."""
        return int(self.recipe.get("theta", {}).get("lmax", self["lmax"]))

    # ---- real-space angular binning --------------------------------------- #
    @cached_property
    def theta_edges(self):
        """Log-spaced angular bin edges (arcmin) for real-space 3x2pt."""
        th = self.recipe.get(
            "theta", {"min_arcmin": 1.0, "max_arcmin": 250.0, "nbins": 20}
        )
        return np.geomspace(
            float(th["min_arcmin"]), float(th["max_arcmin"]), int(th["nbins"]) + 1
        )

    @cached_property
    def theta_nom(self):
        """Nominal geometric bin centres (arcmin) of :attr:`theta_edges`."""
        e = self.theta_edges
        return np.sqrt(e[:-1] * e[1:])

    @property
    def real_blocks(self):
        """Ordered ``(sacc_dtype, stat_key, field_a, field_b)`` blocks for real-space 3x2pt:
        shear ``xi_+, xi_-`` (pair-major), then ``gamma_t`` (lens x source), then lens-auto ``w``."""
        out = []
        for i in range(self.n_source):
            for j in range(i, self.n_source):
                out.append((sacc_io.XI_PLUS, "xip", f"l{i}", f"l{j}"))
                out.append((sacc_io.XI_MINUS, "xim", f"l{i}", f"l{j}"))
        for i in range(self.n_lens):
            for j in range(self.n_source):
                out.append((sacc_io.GAMMA_T, "gammat", f"g{i}", f"l{j}"))
        for i in range(self.n_lens):
            out.append((sacc_io.W_THETA, "w", f"g{i}", f"g{i}"))
        return out

    @property
    def terms(self):
        """The non-Gaussian terms of the covariance: ``covariance.terms``, or the
        super-sample (``ssc``) and connected (``cng``) ones."""
        terms = tuple(self.recipe.get("covariance", {}).get("terms", ("ssc", "cng")))
        unknown = sorted(set(terms) - {"ssc", "cng"})
        if unknown:
            raise ValueError(
                f"unknown covariance.terms {unknown}; choose from ('ssc', 'cng')"
            )
        return terms

    @cached_property
    def covariance_point(self):
        """The survey at the point its covariance is evaluated at: ``covariance.at``
        ({parameter: value}, a chain's best fit say), by default the input point."""
        point = self.recipe.get("covariance", {}).get("at")
        return self.at(point) if point else self

    # ---- data vector ------------------------------------------------------ #
    def sacc(self, bands, op, cov=None, metadata=None):
        """A SACC of ``bands`` (n_pair, n_band) in :attr:`pairs` order, with
        windows ``op`` (n_pair, n_band, lmax + 1), covariance ``cov`` if given,
        and the survey's n(z) as its lens and source tracers."""
        lens = [(self.z, self.nz[f"g{i}"]) for i in range(self.n_lens)]
        source = [(self.z, self.nz[f"l{i}"]) for i in range(self.n_source)]
        s = sacc_io.new_sacc(source, metadata, lens)
        ell = np.arange(self["lmax"] + 1.0)
        leff = self.binning @ ell
        for (a, b), x, w in zip(self.pairs, bands, op):
            kinds = a[0] + b[0]
            dtype = {"gg": sacc_io.CL_GG, "gl": sacc_io.CL_GE, "ll": sacc_io.CL_EE}
            tracers = (self.sacc_name(b), self.sacc_name(a))
            if kinds != "gl":
                tracers = tracers[::-1]
            sacc_io.add_cl(
                s, dtype[kinds], tracers, leff, x, window_ells=ell, window_weights=w.T
            )
        if cov is not None:
            s.add_covariance(cov)
        return s

    def sacc_real(
        self,
        values,
        theta=None,
        cov=None,
        metadata=None,
        *,
        theta_nom=None,
        npairs=None,
        weight=None,
        var_noise=None,
        grid="reporting",
    ):
        """A real-space 3x2pt SACC of ``values`` ``(n_block, n_theta)`` in
        :attr:`real_blocks` order, with angular separations ``theta`` (either
        ``(n_theta,)`` or ``(n_block, n_theta)``), nominal centres ``theta_nom``,
        optional TreeCorr ``npairs``/``weight``/``var_noise``, and covariance ``cov``."""
        lens = [(self.z, self.nz[f"g{i}"]) for i in range(self.n_lens)]
        source = [(self.z, self.nz[f"l{i}"]) for i in range(self.n_source)]
        s = sacc_io.new_sacc(source, metadata, lens)
        values = np.asarray(values, float)
        rnom = self.theta_nom if theta_nom is None else np.asarray(theta_nom, float)
        if theta is None:
            th_arr = np.broadcast_to(rnom, values.shape)
        else:
            th_arr = np.broadcast_to(np.asarray(theta, float), values.shape)

        def _row(arr, idx):
            return None if arr is None else np.asarray(arr, float)[idx]

        blocks = self.real_blocks
        k = 0
        while k < len(blocks):
            dtype, _, a, b = blocks[k]
            if dtype == sacc_io.XI_PLUS:
                i, j = int(a[1:]), int(b[1:])
                sacc_io.add_xi(
                    s,
                    (i, j),
                    th_arr[k],
                    values[k],
                    values[k + 1],
                    grid=grid,
                    theta_nom=rnom,
                    npairs=_row(npairs, k),
                    weight=_row(weight, k),
                    var_noise=_row(var_noise, slice(k, k + 2)),
                )
                k += 2
            elif dtype == sacc_io.GAMMA_T:
                sacc_io.add_gammat(
                    s,
                    int(a[1:]),
                    int(b[1:]),
                    th_arr[k],
                    values[k],
                    grid=grid,
                    theta_nom=rnom,
                    npairs=_row(npairs, k),
                    weight=_row(weight, k),
                    var_noise=_row(var_noise, k),
                )
                k += 1
            elif dtype == sacc_io.W_THETA:
                sacc_io.add_w(
                    s,
                    (int(a[1:]), int(b[1:])),
                    th_arr[k],
                    values[k],
                    grid=grid,
                    theta_nom=rnom,
                    npairs=_row(npairs, k),
                    weight=_row(weight, k),
                    var_noise=_row(var_noise, k),
                )
                k += 1
            else:
                raise ValueError(f"unsupported real-space block dtype {dtype!r}")
        if cov is not None:
            s.add_covariance(cov)
        return s

    # ---- parameters ------------------------------------------------------- #
    @property
    def truth(self):
        """The input point, by the likelihood's names: the cosmology, the lens biases
        and slopes, shifts and m, then the recipe's ``input`` (any other parameter),
        its ``fixed`` values, and zero (one for a stretch) for a sampled parameter none of them names.
        Without ``sources.m``, m is the mean of :attr:`shear_bias`."""

        def per_bin(sample, key, n):
            default = 0.0
            if key == "m" and self.shear_bias is not None:
                default = self.shear_bias["mean"]
            return np.broadcast_to(self[sample].get(key, default), n).tolist()

        out = dict(self["cosmology"])
        for name, sample, key, n in self._nuisances:
            values = per_bin(sample, key, n)
            out.update({f"{name}_{i}": v for i, v in enumerate(values)})
        out.update(self.recipe.get("input", {}))
        for name, value in self.recipe.get("fixed", {}).items():
            out.setdefault(name, value)
        if "priors" in self.recipe:
            latent = {u for t in self.correlated for u in t.latent}
            basis = self._other_basis
            for name in set(self.priors) - latent - set(out):
                out[name] = basis.get(name, float(name.startswith("stretch_")))
        return out

    @property
    def _other_basis(self):
        """The input cosmology under the other names it can be sampled in."""
        from .cosmology import nu_density_today

        c = self["cosmology"]
        nu = float(nu_density_today(c["m_nu"], self["probe"].get("n_massive_nu", 1)))
        return {
            "Omega_m": (c["omch2"] + c["ombh2"] + nu) / c["h"] ** 2,
            "Omega_b": c["ombh2"] / c["h"] ** 2,
            "A_s_1e9": float(0.1 * np.exp(c["logA"])),
            "w0": -1.0,
        }

    @property
    def shear_bias(self):
        """Mean and either a ``covariance`` matrix or ``scale`` and common
        ``correlation`` of the source bins' multiplicative bias,
        ``sources.shear_bias``, or None."""
        return self["sources"].get("shear_bias")

    @property
    def _nuisances(self):
        """(parameter, recipe section, its key, number of bins)."""
        return (
            ("bias", "lenses", "bias", self.n_lens),
            ("mag_slope", "lenses", "mag_slope", self.n_lens),
            ("delta_z_G", "lenses", "delta_z", self.n_lens),
            ("m", "sources", "m", self.n_source),
            ("delta_z_L", "sources", "delta_z", self.n_source),
        )

    def at(self, values):
        """This survey with the input point ``values`` ({parameter: value} by
        :attr:`truth`'s names, the cosmology by the recipe's; the rest as they are)."""
        truth = self.truth
        point = dict(truth, **values)
        unknown = sorted(
            set(values) - set(truth) | set(values) & set(self._other_basis)
        )
        if unknown:
            raise ValueError(f"not input parameters: {unknown}")
        recipe = copy.deepcopy(self.recipe)
        per_bin = {f"{k[0]}_{i}" for k in self._nuisances for i in range(k[3])}
        other = set(values) - set(self["cosmology"]) - per_bin
        if other:
            recipe["input"] = {
                **recipe.get("input", {}),
                **{k: float(values[k]) for k in other},
            }
        recipe["cosmology"] = {k: float(point[k]) for k in self["cosmology"]}
        for name, sample, key, n in self._nuisances:
            recipe[sample][key] = [float(point[f"{name}_{i}"]) for i in range(n)]
        return Survey(recipe)

    @property
    def reference(self):
        """The input cosmology in the physical basis of the probe's ``reference``."""
        c = self["cosmology"]
        h = c["h"]
        return dict(
            Omega_c=c["omch2"] / h**2,
            Omega_b=c["ombh2"] / h**2,
            h=h,
            n_s=c["n_s"],
            A_s=1e-10 * np.exp(c["logA"]),
            m_nu=c["m_nu"],
        )

    @property
    def priors(self):
        """cloerun priors: ``priors.cosmology`` as given, then each entry of
        ``priors.lenses`` and ``priors.sources`` once per bin (``bias_{i}``), where a
        list holds one value per bin, then a unit Gaussian for each latent parameter
        of :attr:`correlated`."""
        p = self["priors"]
        unknown = sorted(set(p) - {"cosmology", "lenses", "sources", "correlated"})
        if unknown:
            raise ValueError(f"unknown groups of priors: {unknown}")
        out = dict(p["cosmology"])
        for group, n in (("lenses", self.n_lens), ("sources", self.n_source)):
            for name, prior in p[group].items():
                if n > 1 and "{i}" not in name:
                    raise ValueError(
                        f"priors.{group}.{name!r} is missing '{{i}}' placeholder for {n} bins"
                    )
                for k, v in prior.items():
                    if isinstance(v, list) and len(v) != n:
                        raise ValueError(
                            f"priors.{group}.{name}.{k} has {len(v)} entries, expected {n}"
                        )
                for i in range(n):
                    out[name.format(i=i)] = {
                        k: v[i] if isinstance(v, list) else v for k, v in prior.items()
                    }
        for t in self.correlated:
            out.update({u: dict(dist="norm", loc=0.0, scale=1.0) for u in t.latent})
        keep_stretch = bool(self["probe"].get("keep_stretch", False))
        for tracer in self._mode_tracers:
            out.pop(f"delta_z_{tracer[0]}_{tracer[1:]}", None)
            if not keep_stretch:
                out.pop(f"stretch_{tracer[0]}_{tracer[1:]}", None)
        return out

    @cached_property
    def _nz_modes(self):
        """``(modes, prior)`` of ``probe.nz_modes``, or ``(None, None)``."""
        from .systematics import NzModes

        path = self["probe"].get("nz_modes")
        return NzModes.load(path) if path else (None, None)

    @property
    def _mode_tracers(self):
        """Tracers whose n(z) the modes move; their shifts are not sampled as well."""
        modes = self._nz_modes[0]
        if modes is None:
            return []
        moved = np.any(modes.directions != 0, axis=(0, 2))
        return [t for t, m in zip(modes.tracers, moved) if m]

    @property
    def fixed(self):
        """Parameters the likelihood holds fixed: ``m_nu`` at the input point unless
        it is sampled, and the recipe's ``fixed``."""
        out = {"m_nu": self["cosmology"]["m_nu"], **self.recipe.get("fixed", {})}
        return {k: v for k, v in out.items() if k not in self.priors}

    def model(self, name):
        """This survey with the recipe's block ``models.<name>`` merged over it
        (:func:`sp_validation.recipe_3x2pt.merge_recipe`)."""
        return Survey(recipe_3x2pt.apply_model(self.recipe, name))

    @cached_property
    def correlated(self):
        """The jointly Gaussian priors, as :class:`~.priors.GaussianTransform`: the
        prior that comes with the n(z) modes of ``probe.nz_modes``, that of
        :attr:`shear_bias`, and the entries of ``priors.correlated``, each with
        ``parameters``, ``mean``, and either ``covariance`` or ``scale`` and a
        common ``correlation``. The modes' prior holds the shear biases correlated
        with them, so it replaces the other priors of those parameters."""
        modes = self._nz_modes[1]
        return self._stated_correlated + ([] if modes is None else [modes])

    @property
    def _stated_correlated(self):
        from .priors import GaussianTransform

        modes = self._nz_modes[1]
        held = set() if modes is None else set(modes.parameters)
        entries = list(self.recipe.get("priors", {}).get("correlated", ()))
        if self.shear_bias is not None:
            entries.append(dict(self.shear_bias, parameters=["m_{i}"]))
        out = []
        for entry in entries:
            names = [
                name.format(i=i)
                for name in entry["parameters"]
                for i in (range(self.n_source) if "{i}" in name else (0,))
            ]
            if "covariance" in entry:
                cov = np.asarray(entry["covariance"], float)
            else:
                scale = np.broadcast_to(np.asarray(entry["scale"], float), len(names))
                rho = float(entry["correlation"])
                cov = np.outer(scale, scale) * (rho + (1 - rho) * np.eye(len(names)))
            mean = np.broadcast_to(np.asarray(entry["mean"], float), len(names))
            keep = [i for i, name in enumerate(names) if name not in held]
            if keep:
                out.append(GaussianTransform(names, mean, cov).marginalize(keep))
        return out

    @property
    def point(self):
        """:attr:`truth` with the latent parameters of :attr:`correlated` that give
        it (an amplitude the input does not name is zero)."""
        out = dict(self.truth)
        for t in self.correlated:
            values = [out.get(name, 0.0) for name in t.parameters]
            out.update(zip(t.latent, t.inverse(np.array(values)).tolist()))
        return out

    def priors_with_baryon(self, preset: str = "uninformative") -> dict:
        """Return :attr:`priors` with ``HMCode_logT_AGN`` set to a named baryon prior preset.

        Looks up ``preset`` in ``recipe["baryon_priors"]`` first, falling back to
        :data:`sp_validation.cloe.priors.BARYON_PRIOR_PRESETS` (``"uninformative"``
        flat ``[7.3, 8.5]``, ``"wide_gas"`` ``7.85 +/- 0.25``, or legacy/outdated
        ``"lsx_ggl_ksz_tsz"`` / ``"lsx_ggl_ksz_tsz_legacy"`` ``7.70 +/- 0.12``).
        """
        from .priors import BARYON_PRIOR_PRESETS

        presets = dict(BARYON_PRIOR_PRESETS)
        presets.update(self.recipe.get("baryon_priors", {}))
        if preset not in presets:
            raise ValueError(
                f"unknown baryon prior preset {preset!r}; choose from {sorted(presets)}"
            )
        out = self.priors
        out["HMCode_logT_AGN"] = dict(presets[preset])
        return out

    def with_choices(
        self,
        *,
        baryon_prior: str | None = None,
        alignment_prior: str | None = None,
        a2_prior: str | None = None,
        b_ta_prior: str | None = None,
        neutrino_prior: str | None = None,
        cosmology_priors: str | None = None,
    ) -> "Survey":
        """Return a new :class:`Survey` with composable 3x2pt analysis choices applied.

        Every argument is optional; passing all ``None`` returns ``self`` unchanged.
        Presets are read from the recipe (``baryon_priors``, ``alignment_priors``,
        ``a2_priors``, ``b_ta_priors``, ``neutrino_priors``, ``cosmology_prior_sets``)
        so changing any preliminary analysis choice requires no code edit.
        """
        if all(
            v is None
            for v in (
                baryon_prior,
                alignment_prior,
                a2_prior,
                b_ta_prior,
                neutrino_prior,
                cosmology_priors,
            )
        ):
            return self

        import copy

        from .priors import BARYON_PRIOR_PRESETS

        recipe = copy.deepcopy(self.recipe)
        priors_cfg = recipe.setdefault("priors", {})
        cosmo_p = priors_cfg.setdefault("cosmology", {})
        src_p = priors_cfg.setdefault("sources", {})
        fixed_cfg = recipe.setdefault("fixed", {})
        input_cfg = recipe.setdefault("input", {})
        probe_cfg = recipe.setdefault("probe", {})
        choices_cfg = dict(recipe.get("choices") or {})

        def _merge_drop(dst: dict, src: dict) -> None:
            for k, v in src.items():
                if v is None:
                    dst.pop(k, None)
                else:
                    dst[k] = copy.deepcopy(v)

        if baryon_prior is not None:
            presets = dict(BARYON_PRIOR_PRESETS)
            presets.update(recipe.get("baryon_priors", {}))
            if baryon_prior not in presets:
                raise ValueError(
                    f"unknown baryon_prior {baryon_prior!r}; choose from {sorted(presets)}"
                )
            cosmo_p["HMCode_logT_AGN"] = copy.deepcopy(presets[baryon_prior])
            choices_cfg["baryon_prior"] = baryon_prior

        if alignment_prior is not None:
            presets = recipe.get("alignment_priors") or {}
            if alignment_prior not in presets:
                raise ValueError(
                    f"unknown alignment_prior {alignment_prior!r}; choose from {sorted(presets)}"
                )
            spec = presets[alignment_prior]
            _merge_drop(cosmo_p, spec.get("cosmology", {}))
            _merge_drop(src_p, spec.get("sources", {}))
            if "A_IA_{i}" in src_p:
                input_cfg.pop("A_IA", None)
                input_cfg.pop("eta_IA", None)
                fixed_cfg.pop("A_IA", None)
                fixed_cfg.pop("eta_IA", None)
            else:
                for k in list(input_cfg):
                    if k.startswith("A_IA_"):
                        input_cfg.pop(k, None)
            for k, v in (spec.get("input") or {}).items():
                input_cfg[k] = float(v)
            choices_cfg["alignment_prior"] = alignment_prior

        if a2_prior is not None:
            presets = recipe.get("a2_priors") or {}
            if a2_prior not in presets:
                raise ValueError(
                    f"unknown a2_prior {a2_prior!r}; choose from {sorted(presets)}"
                )
            spec = presets[a2_prior]
            _merge_drop(fixed_cfg, spec.get("fixed", {}))
            _merge_drop(cosmo_p, spec.get("cosmology", {}))
            for k, v in (spec.get("input") or {}).items():
                input_cfg[k] = float(v)
            choices_cfg["a2_prior"] = a2_prior

        if b_ta_prior is not None:
            presets = recipe.get("b_ta_priors") or {}
            if b_ta_prior not in presets:
                raise ValueError(
                    f"unknown b_ta_prior {b_ta_prior!r}; choose from {sorted(presets)}"
                )
            spec = presets[b_ta_prior]
            if isinstance(spec, dict):
                fixed_cfg.pop("b_TA", None)
                cosmo_p["b_TA"] = copy.deepcopy(spec)
                input_cfg["b_TA"] = 0.0
            else:
                cosmo_p.pop("b_TA", None)
                fixed_cfg["b_TA"] = float(spec)
                input_cfg["b_TA"] = float(spec)
            choices_cfg["b_ta_prior"] = b_ta_prior

        if neutrino_prior is not None:
            presets = recipe.get("neutrino_priors") or {}
            if neutrino_prior not in presets:
                raise ValueError(
                    f"unknown neutrino_prior {neutrino_prior!r}; choose from {sorted(presets)}"
                )
            spec = presets[neutrino_prior]
            _merge_drop(probe_cfg, spec.get("probe", {}))
            _merge_drop(fixed_cfg, spec.get("fixed", {}))
            _merge_drop(cosmo_p, spec.get("cosmology", {}))
            choices_cfg["neutrino_prior"] = neutrino_prior

        if cosmology_priors is not None:
            presets = recipe.get("cosmology_prior_sets") or {}
            if cosmology_priors not in presets:
                raise ValueError(
                    f"unknown cosmology_priors {cosmology_priors!r}; choose from {sorted(presets)}"
                )
            spec = presets[cosmology_priors]
            _merge_drop(cosmo_p, spec.get("cosmology", {}))
            choices_cfg["cosmology_priors"] = cosmology_priors

        recipe["choices"] = choices_cfg
        return Survey(recipe)

    def choice_record(
        self, *, cut: str | None = None, space: str | None = None
    ) -> dict:
        """Return a JSON-serializable record of every active 3x2pt analysis choice.

        Intended to be stamped into run metadata so any choice changed after seeing
        blinded results is explicitly visible in the output record.
        """
        priors = self.priors
        fixed = self.fixed
        probe = self["probe"]
        rec: dict = {
            "n_lens": self.n_lens,
            "n_source": self.n_source,
            "cut": cut,
            "space": space,
            "baryon_prior": priors.get("HMCode_logT_AGN"),
            "alignment_mode": (
                "per_bin" if "A_IA_0" in priors else "one_amp"
            ),
            "a2_mode": (
                "fixed_0"
                if fixed.get("A2_IA") == 0.0 and "A2_IA" not in priors
                else ("normal" if "A2_IA" in priors and "eta2_IA" not in priors else "free")
            ),
            "b_ta": priors["b_TA"] if "b_TA" in priors else fixed.get("b_TA"),
            "m_nu": priors["m_nu"] if "m_nu" in priors else fixed.get("m_nu"),
            "n_massive_nu": int(probe.get("n_massive_nu", 1)),
            "nbody_power": bool(probe.get("nbody_power", False)),
            "nonlinear_bias": bool(probe.get("nonlinear_bias", False)),
            "clustering_slope": bool(probe.get("clustering_slope", False)),
            "keep_stretch": bool(probe.get("keep_stretch", False)),
            "choices": dict(self.recipe.get("choices") or {}),
        }
        if cut is not None:
            cuts_block = self["real_cuts" if space == "real" else "cuts"]
            if cut in cuts_block and cuts_block[cut] is not None:
                pairs = cuts_block[cut].get("lens_source_pairs")
                if pairs is not None:
                    rec["n_lens_source_pairs"] = len(pairs)
        return rec

    def probe(self, **kw):
        """The probe section of a cloerun run (:mod:`.probe`)."""
        out = dict(
            kind="sp_validation.cloe.probe",
            reference=self.reference,
            threads=1,
            chunk=1,
        )
        out.update(self["probe"])
        stated = self._stated_correlated
        if stated:
            out["correlated_priors"] = [
                dict(
                    parameters=list(t.parameters),
                    mean=t.mean.tolist(),
                    cov=t.cov.tolist(),
                )
                for t in stated
            ]
        out.update(kw)
        return out
