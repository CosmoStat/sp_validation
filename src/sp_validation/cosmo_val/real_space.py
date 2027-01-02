"""Real-space two-point diagnostics for cosmology validation.

This mixin holds the real-space TreeCorr two-point correlation function (2PCF)
ξ± measurement and the aperture-mass dispersion ⟨M_ap²⟩ measurement.
"""

import numpy as np
import treecorr

from sp_validation.correlation import process_gg
from sp_validation.statistics import jackknife_patch_centers

from .. import sacc_io
from .sacc_writers import xi_pairs_to_sacc


class RealSpaceMixin:
    def calculate_2pcf_version(
        self,
        ver,
        npatch=None,
        compute_tomography=False,
        *,
        grid="reporting",
        out=None,
        **treecorr_config,
    ):
        """ξ± of one catalogue version on one binning, for each bin pair.

        The measured pairs are born as one SACC part — the ``("all", "all")``
        pair, or every tomographic bin pair with one ``source_i`` tracer and
        n(z) per bin — sealed under the version's blind
        (:func:`sp_validation.sacc_io.seal`) before it is kept in
        ``self.xi_parts[ver, grid]`` (``self.xi_tomo_parts`` for tomography),
        returned or written, so on a blinded catalogue its true values never
        leave this method. A part already held for ``(ver, grid)`` is reused
        when no ``npatch``, binning or ``out`` is asked for, so the figure rules
        draw the parts they are handed. Use :meth:`calculate_2pcf` to run over
        every version in ``self.versions``.

        Tomographic bin ids map to SACC bins in ascending order, so bin ``i``
        takes column ``i + 1`` of the ``redshift_path`` file, and pairs go in
        as ``(0, 0), (0, 1), …, (n-1, n-1)`` — OneCovariance's bin-pair order.

        Parameters:
            ver (str): The catalogue version to measure.
            npatch (int, optional): Jackknife patches; the instance's
                ``npatch`` by default. With patches the part carries the
                jackknife covariance (across bin pairs too), without them the
                shot-noise diagonal. Seeded patch centres come from the full
                catalogue and are shared by every bin pair.
            compute_tomography (bool, optional): Measure the tomographic bin
                pairs instead of ``("all", "all")``.
            grid (str): The grid tag the part's points carry.
            out (str, optional): Where to write the part as well.
            **treecorr_config: Overrides of the instance's ``treecorr_config``,
                e.g. ``min_sep=1``.

        Means use an unpatched pass with the configured ``bin_slop``.
        Patched covariance uses TreeCorr's default tolerance.
        No unsealed text cache is written; figures reuse the sealed SACC part.

        Returns:
            dict: ``"tomo_bin_{b1}_tomo_bin_{b2}"`` → the part's
            :func:`~sp_validation.sacc_io.xi_correlation` view of that pair,
            shaped like a TreeCorr ``GGCorrelation``.
        """
        reuse = npatch is None and out is None and not treecorr_config
        npatch = int(npatch or self.npatch)
        blind = self.blind(ver)
        parts = self.xi_tomo_parts if compute_tomography else self.xi_parts

        if compute_tomography:
            tomo_bin_ids, tomo_bin_pairs = self._get_tomo_bins(ver)
            if tomo_bin_ids is None or tomo_bin_pairs is None:
                raise ValueError(f"Version {ver} does not have tomography information.")
            index = {b: i for i, b in enumerate(sorted(tomo_bin_ids))}
            self.print_magenta(
                f"Computing tomographic ξ± for {ver} with {len(tomo_bin_pairs)} bins."
            )
        else:
            self.print_magenta(f"Computing non-tomographic ξ± for {ver}.")
            tomo_bin_pairs = [("all", "all")]
            index = {"all": 0}

        part = parts.get((ver, grid)) if reuse else None
        if part is not None:
            sacc_io.expect(part, blind)
        else:
            jackknife = npatch > 1
            gg_config = {
                **self._binning(**treecorr_config),
                "var_method": "jackknife" if jackknife else "shot",
            }
            cols = self._shear_columns(ver, compute_tomography)
            patch_centers = self._patch_centers(cols, npatch)

            measured = []
            for bin1, bin2 in tomo_bin_pairs:
                cat_gal1 = self._bin_catalog(cols, bin1, npatch, patch_centers)
                cat_gal2 = (
                    self._bin_catalog(cols, bin2, npatch, patch_centers)
                    if bin1 != bin2
                    else None
                )

                # Unpatched means; patched covariance at TreeCorr's default
                # tolerance (sp_validation.correlation.process_gg).
                gg = process_gg(gg_config, cat_gal1, cat_gal2)
                measured.append(((index[bin1], index[bin2]), gg))

            nz = self.sacc_nz(ver, tomography=compute_tomography)
            if len(nz) != len(index):
                raise ValueError(
                    f"{ver}: the n(z) file has {len(nz)} distribution column(s) "
                    f"but the catalogue has {len(index)} tomographic bin(s); "
                    "every bin needs its own n(z)"
                )
            correlations = [gg for _, gg in measured]
            covariance = variances = None
            if not jackknife:
                variances = np.concatenate(
                    [np.concatenate([gg.varxip, gg.varxim]) for gg in correlations]
                )
            elif len(correlations) == 1:
                covariance = correlations[0].cov
            else:
                # [ξ+; ξ−] per correlation, in list order: the part's pair-major
                # order, with the cross-pair covariance a per-pair gg.cov drops.
                covariance = treecorr.estimate_multi_cov(correlations, "jackknife")
            s = xi_pairs_to_sacc(
                nz,
                {**self.sacc_metadata(ver), "npatch": npatch},
                [
                    (
                        bins,
                        {
                            "theta": gg.meanr,
                            "xip": gg.xip,
                            "xim": gg.xim,
                            "theta_nom": gg.rnom,
                            "npairs": gg.npairs,
                            "weight": gg.weight,
                        },
                    )
                    for bins, gg in measured
                ],
                grid=grid,
                covariance=covariance,
                variances=variances,
            )
            if out:
                part = sacc_io.save(s, out, blind=blind)
            else:
                part = sacc_io.seal(s, blind)
            parts[ver, grid] = part

        ggs = {
            f"tomo_bin_{b1}_tomo_bin_{b2}": sacc_io.xi_correlation(
                part, bins=(index[b1], index[b2]), grid=grid
            )
            for b1, b2 in tomo_bin_pairs
        }

        self.print_done(f"Done 2PCF for {ver}.")

        return ggs

    def _shear_columns(self, ver, compute_tomography):
        """Positions, calibrated shears, weights and bin labels of a version.

        All arrays come from the same rows of the version's shear catalogue, as
        read by ``self.results[ver]``. The shear is that of each sample measured
        (:meth:`_calibrated_g`): the whole catalogue, or with
        ``compute_tomography`` each tomographic bin. The bin labels are ``None``
        unless ``compute_tomography``.
        """
        with self.results[ver].temporarily_read_data(psf=False):
            dat = self.results[ver].dat_shear
            g1, g2 = self._calibrated_g(ver, dat, compute_tomography)
            return {
                "ra": np.asarray(dat["RA"]),
                "dec": np.asarray(dat["Dec"]),
                "g1": np.asarray(g1),
                "g2": np.asarray(g2),
                "w": np.asarray(self._read_shear_cols(ver, "w_col")),
                "tomo_bin": (
                    np.asarray(dat[self.cc[ver]["shear"]["tomo_bin_col"]])
                    if compute_tomography
                    else None
                ),
            }

    def _patch_centers(self, cols, npatch):
        """Seeded patch centres from the full catalogue of one version."""
        if int(npatch) <= 1:
            return None
        cat = treecorr.Catalog(
            ra=cols["ra"],
            dec=cols["dec"],
            w=cols["w"],
            ra_units=self.treecorr_config["ra_units"],
            dec_units=self.treecorr_config["dec_units"],
        )
        return jackknife_patch_centers(cat, int(npatch))

    def _bin_catalog(self, cols, tomo_bin_id, npatch, patch_centers=None):
        """TreeCorr catalogue of one tomographic bin (``"all"``: every row)."""
        mask = slice(None) if tomo_bin_id == "all" else cols["tomo_bin"] == tomo_bin_id
        return treecorr.Catalog(
            ra=cols["ra"][mask],
            dec=cols["dec"][mask],
            g1=cols["g1"][mask],
            g2=cols["g2"][mask],
            w=cols["w"][mask],
            ra_units=self.treecorr_config["ra_units"],
            dec_units=self.treecorr_config["dec_units"],
            npatch=npatch,
            patch_centers=patch_centers,
        )

    def calculate_2pcf(
        self,
        npatch=None,
        compute_tomography=False,
        **treecorr_config,
    ):
        """
        Calculate the 2PCF ξ± for every catalog version in ``self.versions``.

        Parent function that iterates over ``self.versions`` and delegates the
        per-version computation to :meth:`calculate_2pcf_version`. Results are stored
        in ``self.cat_ggs`` keyed by version.

        Parameters:
            npatch (int, optional): Number of patches to use; defaults to the
            instance's `npatch` attribute.

            compute_tomography (bool, optional): Whether to compute tomographic
            correlations. Defaults to False.

            **treecorr_config: Additional TreeCorr configuration parameters passed
            through to each per-version call.

        Returns:
            dict: ``self.cat_ggs``, mapping each version to its
            ``{"tomo_bin_{b1}_tomo_bin_{b2}": ξ±}`` dict.
        """
        self.cat_ggs = {}
        for ver in self.versions:
            self.cat_ggs[ver] = self.calculate_2pcf_version(
                ver,
                npatch=npatch,
                compute_tomography=compute_tomography,
                **treecorr_config,
            )

        return self.cat_ggs

    def calculate_aperture_mass_dispersion(
        self,
        theta_min=0.3,
        theta_max=200,
        nbins=500,
        nbins_map=15,
        npatch=None,
        compute_tomography=False,
    ):
        """⟨M_ap²⟩ and ⟨M_×²⟩ of every version and bin pair, from its ξ±.

        Both are linear in ξ± (TreeCorr's ``calculateMapSq`` sum, Schneider et
        al. 2002 filter), so they and their covariance T·C·Tᵀ come from the ξ±
        of :meth:`calculate_2pcf_version` on a fine grid: its sealed part, for
        every bin pair concealed on a blinded catalogue, whose shift, the same
        in every patch, leaves C unchanged.
        """
        theta_map = np.geomspace(theta_min * 5, theta_max / 2, nbins_map)
        self._map2 = {"theta_map": theta_map}
        bin_size = np.log(theta_max / theta_min) / nbins

        for ver in self.versions:
            ggs = self.calculate_2pcf_version(
                ver,
                npatch=npatch,
                compute_tomography=compute_tomography,
                grid="aperture_mass",
                min_sep=theta_min,
                max_sep=theta_max,
                nbins=nbins,
            )
            self._map2[ver] = {}
            for key, gg in ggs.items():
                transform = _map2_transform(theta_map, gg.meanr, bin_size)
                mapsq, mxsq = np.split(transform @ np.concatenate([gg.xip, gg.xim]), 2)
                variances = np.split(np.diag(transform @ gg.cov @ transform.T), 2)
                self._map2[ver][key] = {
                    "mapsq": mapsq,
                    "mxsq": mxsq,
                    "varmapsq": variances[0],
                    "varmxsq": variances[1],
                }
            self.print_done(f"Done aperture-mass dispersion for {ver}.")

    @property
    def map2(self):
        if not hasattr(self, "_map2"):
            self.calculate_aperture_mass_dispersion()
        return self._map2


def _map2_transform(radii, theta, bin_size):
    """The matrix taking [ξ+, ξ−] on a log grid to [⟨M_ap²⟩, ⟨M_×²⟩] at ``radii``.

    TreeCorr's ``calculateMapSq`` sum with the Schneider et al. (2002) filter:
    ⟨M_ap²⟩, ⟨M_×²⟩ = Σ s² (T+ ξ+ ± T− ξ−) dlnθ / 2, s = θ/R, T± zero for s ≥ 2.
    """
    s = np.minimum(np.outer(1.0 / radii, theta), 2.0)
    ssq = s * s
    tp = 12.0 / (5.0 * np.pi) * (2.0 - 15.0 * ssq) * np.arccos(s / 2.0)
    tp += (
        s
        * np.sqrt(4.0 - ssq)
        * (120.0 + ssq * (2320.0 + ssq * (-754.0 + ssq * (132.0 - 9.0 * ssq))))
        / (100.0 * np.pi)
    )
    tm = 3.0 / (70.0 * np.pi) * s * ssq * (4.0 - ssq) ** 3.5
    tp, tm = (x * ssq * 0.5 * bin_size for x in (tp, tm))
    return np.block([[tp, tm], [tp, -tm]])
