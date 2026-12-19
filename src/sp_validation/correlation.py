"""Layout-independent full-sample means with patched covariance measurements."""

import json
from pathlib import Path

import numpy as np
import treecorr


class SingleExposureShapes:
    """Galaxies with one shape per exposure, for ξ± of different exposures.

    :func:`process_gg` takes it in place of a Catalog and leaves out the pairs
    whose two shapes come from the same exposure. An additive error of one
    exposure, such as a PSF-model or background residual, reaches ξ± only
    through those pairs.

    ``ra`` and ``dec`` (degrees) are per galaxy. The other arrays hold one row
    per shape: the index ``galaxy`` into them, the ``exposure``, the weight
    ``w`` and the calibrated shear ``g1``, ``g2``. The shapes' weights sum to
    the galaxy's weight. ``regions`` (``npatch``, ``patch_centers``, ``rng``)
    sets the jackknife regions, as for a Catalog.
    """

    def __init__(self, ra, dec, galaxy, exposure, w, g1, g2, **regions):
        galaxy = np.asarray(galaxy)
        exposure = np.asarray(exposure)
        order = np.lexsort((galaxy, exposure))
        galaxy, exposure = galaxy[order], exposure[order]
        if np.any((np.diff(galaxy) == 0) & (np.diff(exposure) == 0)):
            raise ValueError("a galaxy has two shapes on one exposure")
        w, g1, g2 = (np.asarray(x, dtype=float)[order] for x in (w, g1, g2))
        total = np.bincount(galaxy, w, len(ra))
        seen = total > 0
        mean = [
            np.bincount(galaxy, w * g, len(ra))[seen] / total[seen] for g in (g1, g2)
        ]
        self.coadd = treecorr.Catalog(
            ra=np.asarray(ra)[seen],
            dec=np.asarray(dec)[seen],
            ra_units="deg",
            dec_units="deg",
            w=total[seen],
            g1=mean[0],
            g2=mean[1],
            **regions,
        )
        row = (np.cumsum(seen) - 1)[galaxy]
        self._shapes = dict(row=row, exposure=exposure, w=w, g1=g1, g2=g2)

    def __len__(self):
        return len(self._shapes["row"])

    @property
    def npatch(self):
        return self.coadd.npatch

    def unpatched(self):
        """The same shapes, with no spatial partition."""
        new = object.__new__(type(self))
        new.coadd, new._shapes = _unpatched_catalog(self.coadd), self._shapes
        return new

    def exposures(self):
        """``{exposure: [Catalog per jackknife region]}`` of the single shapes."""
        s, cat = self._shapes, self.coadd
        patch = (
            np.zeros(len(s["row"]), int) if cat.patch is None else cat.patch[s["row"]]
        )
        order = np.lexsort((patch, s["exposure"]))
        unit = s["exposure"][order] * cat.npatch + patch[order]
        out = {}
        for rows in np.split(order, np.flatnonzero(np.diff(unit)) + 1):
            part = treecorr.Catalog(
                ra=cat.ra[s["row"][rows]],
                dec=cat.dec[s["row"][rows]],
                ra_units="rad",
                dec_units="rad",
                w=s["w"][rows],
                g1=s["g1"][rows],
                g2=s["g2"][rows],
                **(
                    {}
                    if cat.npatch == 1
                    else dict(patch=int(patch[rows[0]]), npatch=cat.npatch)
                ),
            )
            out.setdefault(int(s["exposure"][rows[0]]), []).append(part)
        return out


def different_exposures(config, cat1, cat2=None):
    """ξ± of pairs of shapes from different exposures: the pair sums of the
    coadded shapes less those of each exposure on its own. ``weight``, ``meanr``
    and the jackknife describe these pairs; ``npairs`` counts pairs of galaxies."""
    gg, same = treecorr.GGCorrelation(config), treecorr.GGCorrelation(config)
    gg.process(cat1.coadd, None if cat2 is None else cat2.coadd, finalize=False)
    same.npatch1, same.npatch2 = gg.npatch1, gg.npatch2
    first = cat1.exposures()
    second = None if cat2 is None else cat2.exposures()
    for exposure, parts in first.items():
        if second is None:
            same.process(parts, initialize=False, finalize=False)
        elif exposure in second:
            same.process(parts, second[exposure], initialize=False, finalize=False)
    for total, part in [(gg, same)] + [
        (gg.results[pair], part) for pair, part in same.results.items()
    ]:
        for name in ("xip", "xim", "xip_im", "xim_im", "meanr", "meanlogr", "weight"):
            getattr(total, name)[:] -= getattr(part, name)
    var1 = treecorr.calculateVarG(cat1.coadd)
    gg.finalize(var1, var1 if cat2 is None else treecorr.calculateVarG(cat2.coadd))
    return gg


def _measurement_configs(config):
    """Return the explicit means settings and default-tolerance patched settings."""
    means = dict(config)
    patched = dict(config)
    patched.pop("bin_slop", None)
    return {"means": means, "patched": patched}


def measurement_matches(path, config):
    """Whether a cache records the current means and patched configurations."""
    metadata = Path(str(path) + ".json")
    if not Path(path).exists() or not metadata.exists():
        return False
    recorded = json.loads(metadata.read_text())
    recorded_configs = recorded.get("configs")
    if recorded.get("means") != "unpatched" or not isinstance(recorded_configs, dict):
        return False
    expected_configs = _measurement_configs(config)
    if config.get("min_top") is not None:
        # With the root depth pinned, threads affect reduction round-off,
        # not the approximation. A plotting job can reuse a multi-core product.
        for settings in (*expected_configs.values(), *recorded_configs.values()):
            if isinstance(settings, dict):
                settings.pop("num_threads", None)
    return recorded_configs == expected_configs


def write_measurement_metadata(path, config):
    """Record both TreeCorr configurations beside a cached product."""
    Path(str(path) + ".json").write_text(
        json.dumps({"means": "unpatched", "configs": _measurement_configs(config)})
        + "\n"
    )


def _unpatched_catalog(cat):
    """The same positions, shears and weights, with no spatial partition."""
    if isinstance(cat, SingleExposureShapes):
        return cat.unpatched()
    if cat.ra is not None:
        positions = dict(ra=cat.ra, dec=cat.dec, ra_units="rad", dec_units="rad")
        if cat.r is not None:
            positions["r"] = cat.r
    else:
        positions = dict(x=cat.x, y=cat.y)
        if cat.z is not None:
            positions["z"] = cat.z
    return treecorr.Catalog(
        **positions, g1=cat.g1, g2=cat.g2, w=cat.w, wpos=cat.wpos, npatch=1
    )


def measure_with_patches(
    measure, catalogs, config, means=None, unpatched_catalogs=None
):
    """Return means and a patched measurement with distinct TreeCorr settings.

    ``measure(catalogs, config)`` must return a fresh measurement of the
    supplied catalogue mapping. ``config`` describes the means pass, including
    its explicit ``bin_slop``. The patched pass omits ``bin_slop`` so TreeCorr
    uses its standard default. A cached ``means`` can be reused for repeated
    covariance draws of the same catalogue. ``unpatched_catalogs``, when
    provided, supplies prebuilt unpatched counterparts for ``catalogs`` so
    TreeCorr reuses their internal trees across bin pairs. With no patches,
    one means-config measurement supplies both products.
    """
    configs = _measurement_configs(config)
    if all(cat.npatch == 1 for cat in catalogs.values()):
        patched = measure(catalogs, configs["means"])
        return (patched if means is None else means), patched

    patched = measure(catalogs, configs["patched"])
    if means is None:
        if unpatched_catalogs is not None:
            unpatched = unpatched_catalogs
        else:
            unpatched = {}
            # Preserve aliases, including an auto-correlation passed as a cross-pair.
            copies = {}
            for key, cat in catalogs.items():
                if id(cat) not in copies:
                    copies[id(cat)] = _unpatched_catalog(cat)
                unpatched[key] = copies[id(cat)]
        means = measure(unpatched, configs["means"])
    return means, patched


def process_gg(config, cat1, cat2=None, *, unpatched1=None, unpatched2=None):
    """Measure GG means with ``config`` and patched resampling at TreeCorr's default.

    The shared two-pass mechanism omits ``bin_slop`` only from the patched
    configuration. Covariance estimates, including joint and derived-statistic
    jackknives, retain TreeCorr's per-patch results. Published pair counts,
    weights, separations and complex correlations come from the means pass.

    Given :class:`SingleExposureShapes` in place of Catalogs, only pairs of
    shapes from different exposures are measured. Optional ``unpatched1`` /
    ``unpatched2`` reuse prebuilt unpatched catalogues (and their ball-trees)
    across tomographic pairs.
    """
    catalogs = {"cat1": cat1}
    if cat2 is not None:
        catalogs["cat2"] = cat2
    unpatched = None
    if unpatched1 is not None and (cat2 is None or unpatched2 is not None):
        unpatched = {"cat1": unpatched1}
        if cat2 is not None:
            unpatched["cat2"] = unpatched2

    def measure(cats, measurement_config):
        cfg = dict(measurement_config)
        if all(cat.npatch == 1 for cat in cats.values()):
            cfg["var_method"] = "shot"
        if isinstance(cats["cat1"], SingleExposureShapes):
            return different_exposures(cfg, cats["cat1"], cats.get("cat2"))
        gg = treecorr.GGCorrelation(cfg)
        gg.process(cats["cat1"], cat2=cats.get("cat2"))
        return gg

    means, gg = measure_with_patches(
        measure, catalogs, config, unpatched_catalogs=unpatched
    )
    if means is not gg:
        # TreeCorr estimates covariance lazily from fields that the means pass
        # replaces below, so freeze the patched-pass estimates first.
        _ = gg.varxip, gg.varxim, gg.cov
        for name in (
            "xip",
            "xim",
            "xip_im",
            "xim_im",
            "meanr",
            "meanlogr",
            "npairs",
            "weight",
        ):
            getattr(gg, name)[:] = getattr(means, name)
    return gg
