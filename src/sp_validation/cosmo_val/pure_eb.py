"""Pure E/B-mode decomposition diagnostic.

Provides :class:`PureEBMixin`, which computes the pure E/B-mode correlation
functions (xi+/xi- pure-mode decomposition) for catalog versions.
"""

import numpy as np

from ..b_modes import calculate_pure_eb_correlation
from .derived_covariance import xi_covariance


class PureEBMixin:
    def calculate_pure_eb(
        self,
        version,
        min_sep=None,
        max_sep=None,
        nbins=None,
        min_sep_int=0.08,
        max_sep_int=300,
        nbins_int=1000,
        npatch=None,
        compute_tomography=False,
        cov_path_int=None,
    ):
        """
        Calculate the pure E/B modes for the given catalog version.

        ξ± is measured on the fine integration grid only, as the version's
        sealed part (:meth:`calculate_2pcf_version`), so a blinded catalogue's
        modes are concealed. The reporting binning (the instance's treecorr_config
        unless overridden) enters as bin edges, snapped onto the fine edges,
        into which :func:`~sp_validation.b_modes.pure_eb_operator` averages
        the modes.

        Parameters
        ----------
        version : str
            The catalog version to compute the pure E/B modes for.
        min_sep, max_sep, nbins : float, float, int, optional
            Reporting binning. Default to the values in self.treecorr_config.
        min_sep_int, max_sep_int, nbins_int : float, float, int, optional
            Integration binning (default: 0.08-300 arcmin, 1000 bins). It must
            extend beyond the reporting range on both sides.
        npatch : int, optional
            Jackknife patch count. Defaults to self.npatch.
        compute_tomography : bool, optional
            Whether to compute the pure E/B modes for every tomographic bin pair
            instead of the non-tomographic pair. Defaults to False.
        cov_path_int : str, optional
            Analytic ξ± covariance on the integration grid. Without it the
            covariance is the jackknife the integration-grid part carries. The
            OneCovariance file includes all pairs for tomography.

        Returns
        -------
        dict
            Mapping of ``"tomo_bin_{b1}_tomo_bin_{b2}"`` (the single key
            ``"tomo_bin_all_tomo_bin_all"`` without tomography) to the results of
            :func:`~sp_validation.b_modes.calculate_pure_eb_correlation`: the six
            pure-mode arrays, their covariance ``cov`` and its ``npatch`` record
            (``None`` for an analytic covariance), the reporting grid and the
            integration-grid ξ±.
        """
        self.print_start(f"Computing {version} pure E/B")

        integration = self._binning(min_sep_int, max_sep_int, nbins_int)
        integration_edges = np.geomspace(
            integration["min_sep"], integration["max_sep"], integration["nbins"] + 1
        )
        reporting = self._binning(min_sep, max_sep, nbins)
        reporting_edges = np.geomspace(
            reporting["min_sep"], reporting["max_sep"], reporting["nbins"] + 1
        )
        ggs_int = self.calculate_2pcf_version(
            version,
            npatch=npatch,
            compute_tomography=compute_tomography,
            grid="integration",
            min_sep=integration["min_sep"],
            max_sep=integration["max_sep"],
            nbins=integration["nbins"],
        )

        parts = self.xi_tomo_parts if compute_tomography else self.xi_parts
        covariance, cov_npatch = xi_covariance(
            parts[version, "integration"], cov_path_int
        )
        results = {}
        for bin_key, gg_int in ggs_int.items():
            cov_xi = covariance[np.ix_(gg_int._rows, gg_int._rows)]
            results[bin_key] = calculate_pure_eb_correlation(
                gg_int.meanr,
                gg_int.xip,
                gg_int.xim,
                gg_int.weight,
                integration_edges,
                cov_xi,
                reporting_edges,
                npatch=cov_npatch,
            )

        return results
