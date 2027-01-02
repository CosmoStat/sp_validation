"""Catalog characterization diagnostics for cosmology validation.

Provides survey-area lookup, sparse footprint count maps, weight histograms,
and additive-bias ``(c1, c2)`` estimation.
"""

import numpy as np
import treecorr
from cs_util.cat import mask_area_deg2, occupied_area_deg2

from ..response import additive_bias, recalibrate


class CatalogCharacterizationMixin:
    @property
    def area(self):
        if not hasattr(self, "_area"):
            self.calculate_area()
        return self._area

    def tomographic_footprint(self, ver):
        """Footprint map of ``ver``'s tomographic (binned) sample.

        ``cov_th.tomo.mask`` when the entry has one, since bins can need data
        the whole sample lacks on part of the sky; otherwise the entry's mask.
        """
        tomo = self.cc[ver].get("cov_th", {}).get("tomo", {})
        return tomo.get("mask", self.cc[ver].get("mask"))

    def tomographic_area(self, ver):
        """Area in deg² of ``ver``'s tomographic footprint."""
        if "mask" in self.cc[ver].get("cov_th", {}).get("tomo", {}):
            return mask_area_deg2(self.tomographic_footprint(ver))
        return self.area[ver]

    def calculate_area(self):
        self.print_start("Calculating area")
        area = {}
        for ver in self.versions:
            self.print_magenta(ver)

            if "mask" not in self.cc[ver]:
                print(
                    "Mask not found in config file, calculating area from binned catalog"
                )
                area[ver] = self.calculate_area_from_binned_catalog(ver)
            else:
                area[ver] = mask_area_deg2(self.cc[ver]["mask"])
            print(f"Area = {area[ver]:.2f} deg^2")

        self._area = area
        self.print_done("Area calculation finished")

    def calculate_area_from_binned_catalog(self, ver):
        """Occupied-pixel area of ``ver``'s catalogue at ``nside_mask``."""
        print(f"nside_mask = {self.nside_mask}")
        with self.results[ver].temporarily_read_data(psf=False):
            ra = self.results[ver].dat_shear["RA"]
            dec = self.results[ver].dat_shear["Dec"]
            return occupied_area_deg2(ra, dec, nside=self.nside_mask)

    def footprint_maps(self):
        """Build one sparse count map per version, shared by every region."""
        from .diagnostic_products import footprint_counts

        for ver in self.versions:
            with self.results[ver].temporarily_read_data(psf=False):
                yield (
                    ver,
                    footprint_counts(
                        self.results[ver].dat_shear["RA"],
                        self.results[ver].dat_shear["Dec"],
                    ),
                )

    def weight_histograms(self, nbins=200):
        """Return weight-weighted counts and edges, with independent bins per version."""
        histograms = {}
        for ver in self.versions:
            with self.results[ver].temporarily_read_data(psf=False):
                w = self._read_shear_cols(ver, "w_col")
                histograms[ver] = np.histogram(w, bins=nbins, weights=w)
        return histograms

    @staticmethod
    def _record_c_g_covariance(record):
        """Return the 2 × 2 jackknife covariance of ``c_g`` from a calibration
        record, or ``None`` if absent."""
        cov = record.get("covariance")
        order = record.get("covariance_order", ())
        if cov is None or "c_g" not in order:
            return None
        offset = sum(
            2 if k in ("c_e", "c_g") else 4 for k in order[: order.index("c_g")]
        )
        return np.asarray(cov, dtype=float)[offset : offset + 2, offset : offset + 2]

    def calculate_additive_bias(self, npatch=None):
        """Additive bias ``(c1, c2)`` with shape-noise and jackknife errors per
        version.

        When a catalogue carries a calibration record (from its header), ``c``
        and its delete-one-tile jackknife covariance come directly from
        ``record["c_g"]`` and ``record["covariance"]``; otherwise they are
        measured with :func:`sp_validation.response.additive_bias` using the
        2PCF jackknife patches (when ``npatch > 1`` and sky coordinates are
        available). Returns ``{ver: {...}}`` and populates :attr:`c1` and
        :attr:`c2`.
        """
        npatch = int(npatch if npatch is not None else getattr(self, "npatch", 1))
        self.print_start("Calculating additive bias:")
        self._c1 = {}
        self._c2 = {}
        self._additive_bias = {}
        for ver in self.versions:
            self.print_magenta(ver)
            with self.results[ver].temporarily_read_data(psf=False):
                dat = self.results[ver].dat_shear
                e1, e2, w = self._read_shear_cols(ver, "e1_col", "e2_col", "w_col")
                rec = getattr(dat, "record", None)
                if rec is not None and "c_g" in rec:
                    c = np.asarray(rec["c_g"], dtype=float)
                    sn = additive_bias([e1, e2], w)["shape_noise"]
                    cov = self._record_c_g_covariance(rec)
                    jk = np.sqrt(np.diag(cov)) if cov is not None else None
                    entry = {
                        "c1": float(c[0]),
                        "c2": float(c[1]),
                        "c1_err_sn": float(sn[0]),
                        "c2_err_sn": float(sn[1]),
                        "c1_err_jk": float(jk[0]) if jk is not None else None,
                        "c2_err_jk": float(jk[1]) if jk is not None else None,
                        "covariance": cov.tolist() if cov is not None else None,
                        "source": "record",
                    }
                    if "bins" in rec:
                        bin_entries = {}
                        for b, brec in rec["bins"].get("records", {}).items():
                            bc = np.asarray(brec["c_g"], dtype=float)
                            bcov = self._record_c_g_covariance(brec)
                            bjk = np.sqrt(np.diag(bcov)) if bcov is not None else None
                            bin_entries[b] = {
                                "c1": float(bc[0]),
                                "c2": float(bc[1]),
                                "c1_err_jk": float(bjk[0]) if bjk is not None else None,
                                "c2_err_jk": float(bjk[1]) if bjk is not None else None,
                                "covariance": (
                                    bcov.tolist() if bcov is not None else None
                                ),
                            }
                        entry["bins"] = bin_entries
                else:
                    g = recalibrate([e1, e2], *self._responses(ver, dat))
                    patch = None
                    if (
                        npatch > 1
                        and hasattr(self, "treecorr_config")
                        and self.treecorr_config is not None
                        and "RA" in dat
                        and "Dec" in dat
                    ):
                        cols = {
                            "ra": np.asarray(dat["RA"]),
                            "dec": np.asarray(dat["Dec"]),
                            "w": np.asarray(w),
                        }
                        patch = treecorr.Catalog(
                            ra=cols["ra"],
                            dec=cols["dec"],
                            ra_units=self.treecorr_config["ra_units"],
                            dec_units=self.treecorr_config["dec_units"],
                            patch_centers=self._patch_centers(cols, npatch),
                        ).patch
                    res = additive_bias(g, w, groups=patch)
                    c = res["c"]
                    sn = res["shape_noise"]
                    jk = res.get("jackknife")
                    cov = res.get("covariance")
                    entry = {
                        "c1": float(c[0]),
                        "c2": float(c[1]),
                        "c1_err_sn": float(sn[0]),
                        "c2_err_sn": float(sn[1]),
                        "c1_err_jk": float(jk[0]) if jk is not None else None,
                        "c2_err_jk": float(jk[1]) if jk is not None else None,
                        "covariance": cov.tolist() if cov is not None else None,
                        "source": "patches" if patch is not None else "shape_noise",
                    }
                self._c1[ver], self._c2[ver] = entry["c1"], entry["c2"]
                self._additive_bias[ver] = entry
        self.print_done("Finished additive bias calculation.")
        return self._additive_bias

    @property
    def c1(self):
        if not hasattr(self, "_c1"):
            self.calculate_additive_bias()
        return self._c1

    @property
    def c2(self):
        if not hasattr(self, "_c2"):
            self.calculate_additive_bias()
        return self._c2
