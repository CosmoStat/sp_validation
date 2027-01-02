"""COSEBIs diagnostic: complete orthogonal E/B integrals.

Mixin providing COSEBIs calculation for :class:`~sp_validation.cosmo_val.CosmologyValidation`.
"""

import numpy as np

from ..b_modes import calculate_cosebis
from .derived_covariance import xi_covariance


class CosebisMixin:
    def calculate_cosebis(
        self,
        version,
        min_sep_int=0.5,
        max_sep_int=500,
        nbins_int=1000,
        npatch=None,
        nmodes=10,
        cov_path=None,
        scale_cuts=None,
        evaluate_all_scale_cuts=False,
        compute_tomography=False,
        min_sep=None,
        max_sep=None,
        nbins=None,
    ):
        """
        Calculate COSEBIs from a finely-binned correlation function.

        COSEBIs fundamentally require fine binning for accurate transformations.
        This function computes a single, finely-binned correlation function using
        integration binning parameters and can evaluate either a single scale cut
        (full range) or multiple scale cuts systematically.

        Parameters
        ----------
        version : str
            The catalog version to compute the COSEBIs for.
        min_sep_int : float, optional
            Minimum separation for integration binning (fine binning for COSEBIs).
            Defaults to 0.5 arcmin.
        max_sep_int : float, optional
            Maximum separation for integration binning (fine binning for COSEBIs).
            Defaults to 500 arcmin.
        nbins_int : int, optional
            Number of bins for integration binning (fine binning for COSEBIs).
            Defaults to 1000.
        npatch : int, optional
            Number of patches for the jackknife resampling. Defaults to self.npatch.
        nmodes : int, optional
            Number of COSEBIs modes to compute. Defaults to 10.
        cov_path : str, optional
            Path to the OneCovariance integration-grid matrix, including all
            pairs for tomography.
        scale_cuts : list of tuples, optional
            Explicit list of (min_theta, max_theta) scale cuts to evaluate.
            Overrides evaluate_all_scale_cuts when provided.
        evaluate_all_scale_cuts : bool, optional
            If True, evaluates COSEBIs for all possible scale cut combinations
            using the reporting binning parameters. Ignored when scale_cuts is
            provided. Defaults to False.
        compute_tomography : bool, optional
            If True, computes COSEBIs for all tomographic bin combinations. Defaults to False.s
        min_sep : float, optional
            Minimum separation for reporting binning (only used when
            evaluate_all_scale_cuts=True). Defaults to self.treecorr_config["min_sep"].
        max_sep : float, optional
            Maximum separation for reporting binning (only used when
            evaluate_all_scale_cuts=True). Defaults to self.treecorr_config["max_sep"].
        nbins : int, optional
            Number of bins for reporting binning (only used when
            evaluate_all_scale_cuts=True). Defaults to self.treecorr_config["nbins"].

        Returns
        -------
        dict
            When a single scale cut: Dictionary containing COSEBIs results
            with E/B modes, covariances, and statistics.
            When multiple scale cuts: Dictionary with scale cut tuples as
            keys and results dictionaries as values.
        """
        self.print_start(f"Computing {version} COSEBIs")

        # Calculate single fine-binned correlation function for COSEBIs, as the
        # sealed part: on a blinded catalogue the COSEBIs are concealed with it.
        print(
            f"Computing fine-binned 2PCF with {nbins_int} bins from {min_sep_int} to "
            f"{max_sep_int} arcmin"
        )

        ggs = self.calculate_2pcf_version(
            version,
            npatch=npatch,
            compute_tomography=compute_tomography,
            grid="integration",
            min_sep=min_sep_int,
            max_sep=max_sep_int,
            nbins=nbins_int,
        )
        parts = self.xi_tomo_parts if compute_tomography else self.xi_parts
        part = parts[version, "integration"]
        covariance, cov_npatch = xi_covariance(part, cov_path)
        results = {bin_key: None for bin_key in ggs}

        for bin_key in ggs.keys():
            rows = ggs[bin_key]._rows
            pair_cov = covariance[np.ix_(rows, rows)]
            # The same scale cuts apply to each pair.
            if scale_cuts is not None:
                # Explicit scale cuts provided
                print(f"Evaluating {len(scale_cuts)} explicit scale cuts")
                results[bin_key] = calculate_cosebis(
                    gg=ggs[bin_key],
                    nmodes=nmodes,
                    scale_cuts=scale_cuts,
                    cov_xi=pair_cov,
                    npatch=cov_npatch,
                )
            elif evaluate_all_scale_cuts:
                # Use reporting binning parameters or inherit from class config
                binning = self._binning(min_sep, max_sep, nbins)
                min_sep, max_sep, nbins = (
                    binning["min_sep"],
                    binning["max_sep"],
                    binning["nbins"],
                )

                # Generate scale cuts using np.geomspace (no TreeCorr needed)
                bin_edges = np.geomspace(min_sep, max_sep, nbins + 1)
                generated_cuts = [
                    (bin_edges[start], bin_edges[stop])
                    for start in range(nbins)
                    for stop in range(start + 1, nbins + 1)
                ]

                print(f"Evaluating {len(generated_cuts)} scale cut combinations")

                # Call b_modes function with scale cuts list
                results[bin_key] = calculate_cosebis(
                    gg=ggs[bin_key],
                    nmodes=nmodes,
                    scale_cuts=generated_cuts,
                    cov_xi=pair_cov,
                    npatch=cov_npatch,
                )
            else:
                # Single scale cut behavior: use full range
                results[bin_key] = calculate_cosebis(
                    gg=ggs[bin_key],
                    nmodes=nmodes,
                    scale_cuts=None,
                    cov_xi=pair_cov,
                    npatch=cov_npatch,
                )
                # Extract single results dict from scale_cuts dictionary
                results[bin_key] = next(iter(results[bin_key].values()))

        return results
