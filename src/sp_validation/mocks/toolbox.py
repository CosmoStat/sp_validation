"""Unified UNIONS 4-rung synthetic-data toolbox.

Composes the four rungs of the synthetic-data ladder under one cosmology JSON
input and one downstream SACC product contract:

1. **Rung 1 — Noiseless theory vector** (:mod:`sp_validation.mocks.noiseless`):
   exact theory predictions (``xi_pm``, ``pseudo-C_ell``, ``COSEBIs``) with the
   survey's real ``n(z)``, bandpower windows, and covariance.
2. **Rung 2 — Unconstrained GLASS mocks** (``source_placement='mock'``):
   mock galaxies sampled per matter shell inside the survey footprint mask with
   linear source bias, uniform weights, and drawn (or zero) shape noise.
3. **Rung 3 — Catalogue twin** (``source_placement='data'``):
   GLASS tomographic skies evaluated by non-uniform SHT at the real v2.0.0
   galaxy positions, keeping real weights and rotated real ellipticities (or
   drawn / zero shape noise).
4. **Rung 4 — Constrained realizations** (:mod:`sp_validation.mocks.constrained`):
   Hoffman-Ribak conditioning of the same GLASS matter shells on either an
   external field (e.g. CMB lensing ``kappa``) or a noisy observed sky
   (Wiener-filtered posterior draws).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..theory import AnalysisCosmology
from .constrained import (
    ExternalFieldConditioning,
    RealSkyConditioning,
    _shell_geometry_from_camb,
)
from .glass import GlassMockConfig, downgrade_mask
from .noiseless import (
    _resolve_cosmology,
    build_noiseless_sacc,
    chi2_against_theory,
    predict_sacc_theory,
)
from .painted import (
    ALIASES,
    default_threads,
    evaluate_alm,
    generate_lensing_maps,
    paint_catalogue,
    paint_shear,
    prepare_lensing_spectra,
    shear_alm,
)

__all__ = [
    "RUNG_DESCRIPTIONS",
    "dropped_effects",
    "generate_sampled_catalogue",
    "generate_catalogue",
    "measure_catalogue_to_sacc",
    "build_noiseless_sacc",
    "chi2_against_theory",
    "predict_sacc_theory",
]

RUNG_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "rung1_noiseless": {
        "name": "Noiseless theory vector",
        "purpose": "Test likelihood input handling, bandpower windows, ordering, and parameter recovery without sample variance.",
        "key_property": "chi2 == 0 on read-back at the generating cosmology.",
    },
    "rung2_unconstrained": {
        "name": "Unconstrained GLASS mocks (mock-sampled sources)",
        "purpose": "Pipeline recovery of known input truth, estimator bias tests, and independent-universe covariance checks.",
        "key_property": "Ensemble mean recovers shell-ensemble theory; mock sources carry shell-level source clustering.",
    },
    "rung3_catalogue_twin": {
        "name": "Catalogue twin (real-catalogue source placement)",
        "purpose": "Feed the pipeline the real survey's galaxy positions, weights, mask sub-pixel geometry, and empirical |e| scatter.",
        "key_property": "Per-bin n_eff, sigma_e, weight distribution, and |e| match the real catalogue exactly.",
    },
    "rung4_constrained_external": {
        "name": "Constrained realizations — external field (Hoffman-Ribak)",
        "purpose": "Correlate UNIONS shear/density shells with an external field (e.g. ACT/SPT CMB lensing kappa) for cross-covariance and response.",
        "key_property": "Cross-spectra recover s_ell * t_o(ell) by Stein's lemma while marginal shear autos stay unchanged.",
    },
    "rung4_constrained_realsky": {
        "name": "Constrained realizations — real sky (Wiener posterior draws)",
        "purpose": "Draw skies conditioned on a noisy observed field for conditional systematics studies sharing real large-scale structure.",
        "key_property": "Mean converges to Wiener filter W_ell d; scatter equals posterior variance (1 - W_ell) S_ell < S_ell (not unconditional survey covariance).",
    },
}


def _has_nonzero_coeff(
    val: float | Sequence[float] | Mapping[int | str, float],
) -> bool:
    if isinstance(val, Mapping):
        return any(float(v) != 0.0 for v in val.values())
    if np.ndim(val) == 0:
        return float(val) != 0.0
    return bool(np.any(np.asarray(val, dtype=float) != 0.0))


def dropped_effects(
    *,
    source_placement: Literal["mock", "data"],
    shape_noise: Literal["rotated", "drawn", "none"],
    shear: Literal["gamma", "reduced"] = "gamma",
    shell_transform: Literal["lognormal", "gaussian"] = "lognormal",
    conditioning_mode: Literal["external", "realsky"] | None = None,
    alpha: float | Sequence[float] | Mapping[int | str, float] = 0.0,
    beta: float | Sequence[float] | Mapping[int | str, float] = 0.0,
) -> list[str]:
    """Explicit list of physical / observational effects absent from a mock."""
    dropped: list[str] = []
    if source_placement == "mock":
        dropped.extend(
            [
                "real_galaxy_positions_and_subpixel_mask",
                "empirical_shear_weight_distribution",
                "empirical_ellipticity_modulus_distribution",
            ]
        )
    else:
        dropped.append("source_clustering")
        if shape_noise == "drawn":
            dropped.append("empirical_ellipticity_modulus_distribution")

    if shape_noise == "none":
        dropped.append("shape_noise")
    if shear == "gamma":
        dropped.append("reduced_shear")
    if shell_transform == "gaussian":
        dropped.append("non_gaussian_matter_pdf_and_connected_covariance")
    else:
        dropped.append("exact_nbody_non_gaussian_covariance")
    if conditioning_mode == "realsky":
        dropped.append("unconditional_cosmic_variance_in_constrained_modes")
    if not (_has_nonzero_coeff(alpha) or _has_nonzero_coeff(beta)):
        dropped.append("psf_leakage")
    return dropped


def _validate_placement_and_noise(
    source_placement: Literal["mock", "data"],
    shape_noise: Literal["rotated", "drawn", "none"],
) -> None:
    if source_placement not in ("mock", "data"):
        raise ValueError(
            f"source_placement must be 'mock' or 'data'; got {source_placement!r}"
        )
    if shape_noise not in ("rotated", "drawn", "none"):
        raise ValueError(
            f"shape_noise must be 'rotated', 'drawn', or 'none'; got {shape_noise!r}"
        )
    if source_placement == "mock" and shape_noise == "rotated":
        raise ValueError(
            "shape_noise='rotated' requires source_placement='data' "
            "(mock-sampled sources have no empirical |e| to rotate)"
        )


def generate_sampled_catalogue(
    output_path: str | Path,
    *,
    nz_path: str | Path,
    mask_path: str | Path | np.ndarray,
    cache_dir: str | Path,
    seed: int,
    n_arcmin2: float | Sequence[float],
    sigma_e: float | Sequence[float] | None = None,
    bias: float | Sequence[float] = 1.0,
    cosmology: str | Path | AnalysisCosmology | Mapping[str, Any] | None = None,
    nside: int = 1024,
    lmax: int | None = None,
    dx: float = 200.0,
    zmax: float = 3.5,
    limber: bool = True,
    shape_noise: Literal["drawn", "none"] = "drawn",
    shear: Literal["gamma", "reduced"] = "gamma",
    shell_transform: Literal["lognormal", "gaussian"] = "lognormal",
    conditioning: ExternalFieldConditioning | RealSkyConditioning | None = None,
    pol_factor: int = -1,
    workers: int = 1,
    nthreads: int | None = None,
    epsilon: float = 1e-10,
    overwrite: bool = False,
    maps_output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a Rung-2 (or Rung-4 mock-sampled) tomographic HDF5 catalogue.

    Draws the exact same GLASS matter shell sequence ``delta_s`` as
    :func:`sp_validation.mocks.painted.generate_lensing_maps` for ``seed``,
    samples source positions per shell inside ``mask`` with
    ``glass.points.positions_from_delta``, and evaluates each shell's exact
    unwindowed convergence and shear via ``ducc0`` (:func:`evaluate_alm`).
    Optionally also writes the matching projected ``kappa_alm.npz`` and
    ``spectra.npz`` into ``maps_output_dir`` so a paired Rung-3 catalogue twin
    can paint the exact same GLASS realization without regenerating shells.
    """
    import glass
    import h5py
    import healpy as hp

    from .constrained import generate_conditioned_matter_maps

    _validate_placement_and_noise("mock", shape_noise)
    if shape_noise == "drawn" and sigma_e is None:
        raise ValueError("shape_noise='drawn' requires sigma_e")

    start = time.perf_counter()
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nthreads = default_threads() if nthreads is None else int(nthreads)

    cosmo_params, cosmo_origin = _resolve_cosmology(cosmology)
    cosmo = {**cosmo_params, "source": cosmo_origin}
    nz_arr = np.loadtxt(nz_path)
    if nz_arr.ndim != 2 or nz_arr.shape[1] < 2:
        raise ValueError("nz file must have z plus at least one n(z) column")
    nbins = nz_arr.shape[1] - 1

    def _per_bin(val: float | Sequence[float] | None, name: str) -> list[float]:
        if val is None:
            return [0.0] * nbins
        if isinstance(val, (int, float, np.floating)):
            return [float(val)] * nbins
        seq = [float(x) for x in val]
        if len(seq) != nbins:
            raise ValueError(f"{name} length {len(seq)} != nbins={nbins}")
        return seq

    n_per_bin = _per_bin(n_arcmin2, "n_arcmin2")
    sig_per_bin = _per_bin(sigma_e, "sigma_e")
    bias_per_bin = _per_bin(bias, "bias")

    resolved_lmax = 2 * nside if lmax is None else int(lmax)
    config = GlassMockConfig.from_cosmology(
        cosmo_params,
        nside=nside,
        harmonic_lmax=resolved_lmax,
        seed=seed,
        dx=dx,
        zmax=zmax,
        limber=limber,
        nbins=nbins,
        nz_path=str(nz_path),
        n_arcmin2=n_per_bin,
        sigma_e=sig_per_bin,
        bias=bias_per_bin,
    )

    if isinstance(mask_path, np.ndarray):
        mask_raw = np.asarray(mask_path, dtype=np.float64)
    else:
        mask_raw = hp.read_map(str(mask_path)).astype(np.float64)
    # Use exact fractional visibility in [0, 1] so total footprint area is preserved.
    mask = downgrade_mask(mask_raw, nside, threshold=None)

    pars, shells, spectra, cache = prepare_lensing_spectra(
        config, cache_dir, workers=workers, shell_transform=shell_transform
    )
    gls_mat = spectra["gaussian_cls"]
    shifts = spectra.get("shifts", 1.0)
    weights = np.atleast_2d(spectra["weights"])
    ia_pref = spectra.get("ia_prefactors", np.zeros(len(shells)))

    # Per-shell galaxy density (arcmin^-2) matching the exact weights of each bin.
    ngal_per_bin = [n_per_bin[b] * weights[b] for b in range(nbins)]

    from .painted import _import_fwdmodel

    _, fwdmodel = _import_fwdmodel()
    import jax.numpy as jnp

    _, _, z_eff, w_lens, chi, h_over_h0, omega_m0 = _shell_geometry_from_camb(
        pars, shells
    )
    t_arr, f_arr = fwdmodel.lensing.born_recurrence_coeffs(
        jnp.asarray(z_eff),
        jnp.asarray(w_lens),
        jnp.asarray(chi),
        jnp.asarray(h_over_h0),
        omega_m0,
    )
    t_np = np.asarray(t_arr, dtype=np.float64)
    f_np = np.asarray(f_arr, dtype=np.float64)

    matter_maps = generate_conditioned_matter_maps(
        gls_mat,
        len(shells),
        nside,
        seed,
        conditioning,
        lmax=resolved_lmax,
        shell_transform=shell_transform,
        shifts=shifts,
        ncorr=3,
        nthreads=nthreads,
    )

    pos_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    noise_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))

    save_projected = maps_output_dir is not None
    npix = hp.nside2npix(nside)
    kappa_proj = np.zeros((nbins, npix), dtype=float) if save_projected else None
    kappa2 = np.zeros(npix, dtype=np.float64)
    kappa3 = np.zeros(npix, dtype=np.float64)
    delta3 = np.zeros(npix, dtype=np.float64)

    extra = (
        "e1_noise",
        "e2_noise",
        "g1_true",
        "g2_true",
        "kappa_true",
        "e1_injected",
        "e2_injected",
    )
    output_dtype = np.dtype(
        [
            ("RA", "f8"),
            ("Dec", "f8"),
            ("w_des", "f4"),
            ("TOM_BIN_ID", "i4"),
            ("TRUE_Z", "f4"),
            ("e1", "f4"),
            ("e2", "f4"),
            (ALIASES[0], "f4"),
            (ALIASES[1], "f4"),
        ]
        + [(name, "f4") for name in extra]
    )

    temporary = output.with_suffix(output.suffix + ".partial")
    total_rows = 0
    per_bin_counts = [0] * nbins

    with h5py.File(temporary, "w") as dst:
        table = dst.create_dataset(
            "data",
            shape=(0,),
            maxshape=(None,),
            dtype=output_dtype,
            chunks=(250_000,),
        )
        for s_idx, delta_s in enumerate(matter_maps):
            delta2, delta3 = delta3, delta_s
            kappa_next = (
                (1.0 - t_np[s_idx]) * kappa2
                + t_np[s_idx] * kappa3
                + f_np[s_idx] * delta2
            )
            kappa2, kappa3 = kappa3, kappa_next
            kappa_s = kappa3
            if ia_pref[s_idx] != 0.0:
                kappa_s = kappa_s + ia_pref[s_idx] * delta_s
            if save_projected:
                for b in range(nbins):
                    if weights[b, s_idx] != 0.0:
                        kappa_proj[b] += weights[b, s_idx] * kappa_s

            # Collect sampled positions for all bins in this shell before one SHT.
            shell_ra, shell_dec, shell_bin, shell_z = [], [], [], []
            for b in range(nbins):
                ngal_bs = float(ngal_per_bin[b][s_idx])
                if ngal_bs <= 0.0:
                    continue
                for gal_lon, gal_lat, gal_count in glass.points.positions_from_delta(
                    ngal_bs, delta_s, bias_per_bin[b], mask, rng=pos_rng
                ):
                    if gal_count == 0:
                        continue
                    lon = np.asarray(gal_lon, dtype=float).copy()
                    lon[lon < 0.0] += 360.0
                    lat = np.asarray(gal_lat, dtype=float)
                    z_vals = np.asarray(
                        glass.redshifts(gal_count, shells[s_idx], rng=pos_rng),
                        dtype=np.float32,
                    )
                    shell_ra.append(lon)
                    shell_dec.append(lat)
                    shell_bin.append(np.full(gal_count, b + 1, dtype=np.int32))
                    shell_z.append(z_vals)
                    per_bin_counts[b] += int(gal_count)

            if not shell_ra:
                continue

            ra_all = np.concatenate(shell_ra)
            dec_all = np.concatenate(shell_dec)
            bin_all = np.concatenate(shell_bin)
            z_all = np.concatenate(shell_z)

            # Exact unwindowed evaluation of this shell's convergence and shear.
            kappa_alm_s = hp.map2alm(kappa_s, lmax=resolved_lmax, pol=False, iter=3)
            gamma_alm_s = np.stack([shear_alm(kappa_alm_s), np.zeros_like(kappa_alm_s)])
            kap_gal = evaluate_alm(
                kappa_alm_s[None], ra_all, dec_all, epsilon=epsilon, nthreads=nthreads
            )[0]
            gam_gal = evaluate_alm(
                gamma_alm_s, ra_all, dec_all, epsilon=epsilon, nthreads=nthreads
            )

            rows = np.empty(len(ra_all), dtype=output_dtype)
            rows["RA"] = ra_all
            rows["Dec"] = dec_all
            rows["w_des"] = 1.0
            rows["TOM_BIN_ID"] = bin_all
            rows["TRUE_Z"] = z_all

            for b in range(nbins):
                sel = bin_all == (b + 1)
                if not np.any(sel):
                    continue
                painted = paint_shear(
                    None,
                    None,
                    (kap_gal[sel], gam_gal[0, sel], gam_gal[1, sel]),
                    noise_rng,
                    shear=shear,
                    pol_factor=pol_factor,
                    shape_noise=shape_noise,
                    sigma_e=sig_per_bin[b] if shape_noise == "drawn" else None,
                )
                rows["e1"][sel] = painted["e1"]
                rows["e2"][sel] = painted["e2"]
                rows[ALIASES[0]][sel] = painted["e1"]
                rows[ALIASES[1]][sel] = painted["e2"]
                for name in extra:
                    rows[name][sel] = painted[name]

            new_total = total_rows + len(rows)
            table.resize((new_total,))
            table[total_rows:new_total] = rows
            total_rows = new_total
            print(
                f"Shell {s_idx + 1}/{len(shells)}: +{len(rows)} galaxies (total {total_rows})",
                flush=True,
            )

        rung_name = (
            f"rung4_constrained_{conditioning.mode}"
            if conditioning is not None
            else "rung2_unconstrained"
        )
        dropped = dropped_effects(
            source_placement="mock",
            shape_noise=shape_noise,
            shear=shear,
            shell_transform=shell_transform,
            conditioning_mode=None if conditioning is None else conditioning.mode,
        )
        metadata = dict(
            synthetic_rung=rung_name,
            source_placement="mock",
            shape_noise=shape_noise,
            shear=shear,
            shell_transform=shell_transform,
            conditioning_mode=None if conditioning is None else conditioning.mode,
            seed=seed,
            nside=nside,
            lmax=resolved_lmax,
            nbins=nbins,
            n_arcmin2=n_per_bin,
            sigma_e=sig_per_bin if shape_noise == "drawn" else None,
            bias=bias_per_bin,
            pol_factor=pol_factor,
            cosmology=cosmo,
            spectra_cache=str(cache),
            rows=total_rows,
            bin_counts=per_bin_counts,
            dropped_effects=dropped,
            seconds=time.perf_counter() - start,
        )
        dst.attrs["mock_metadata"] = json.dumps(metadata)
        dst.attrs["is_mock"] = True
        dst.attrs["pol_factor"] = pol_factor

    temporary.replace(output)
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2)
    )

    if save_projected:
        out_maps = Path(maps_output_dir)
        out_maps.mkdir(parents=True, exist_ok=True)
        alms, elms = [], []
        for b in range(nbins):
            alm = hp.map2alm(kappa_proj[b], lmax=resolved_lmax, pol=False, iter=3)
            alms.append(alm)
            elms.append(shear_alm(alm))
        np.savez(
            out_maps / "kappa_alm.npz",
            alm=alms[0] if nbins == 1 else np.array(alms),
            nside=nside,
            bin_ids=np.arange(1, nbins + 1),
        )

        def _cross(first, second):
            vals = np.array([[hp.alm2cl(a, b) for b in second] for a in first])
            return vals[0, 0] if nbins == 1 else vals

        np.savez(
            out_maps / "spectra.npz",
            ell=spectra["ell"],
            cl_kk=spectra["cl_kk"][0, 0] if nbins == 1 else spectra["cl_kk"],
            cl_ee=spectra["cl_ee"][0, 0] if nbins == 1 else spectra["cl_ee"],
            realization_kk=_cross(alms, alms),
            realization_ee=_cross(elms, elms),
            realization_ke=_cross(alms, elms),
            bin_ids=np.arange(1, nbins + 1),
        )
        maps_meta = dict(
            config=asdict(config),
            lmax=resolved_lmax,
            nbins=nbins,
            shell_transform=shell_transform,
            conditioning_mode=None if conditioning is None else conditioning.mode,
            spectra_cache=str(cache),
            source_weights=weights[0].tolist() if nbins == 1 else weights.tolist(),
            pol_factor=1,
            solver_residual=spectra["solver_residual"],
        )
        (out_maps / "maps.json").write_text(json.dumps(maps_meta, indent=2))
        metadata["maps_output_dir"] = str(out_maps)
        output.with_suffix(output.suffix + ".json").write_text(
            json.dumps(metadata, indent=2)
        )

    return metadata


def generate_catalogue(
    output_path: str | Path,
    *,
    source_placement: Literal["mock", "data"],
    shape_noise: Literal["rotated", "drawn", "none"],
    seed: int,
    nz_path: str | Path,
    cache_dir: str | Path,
    cosmology: str | Path | AnalysisCosmology | Mapping[str, Any] | None = None,
    input_catalogue: str | Path | None = None,
    maps_dir: str | Path | None = None,
    mask_path: str | Path | np.ndarray | None = None,
    n_arcmin2: float | Sequence[float] | None = None,
    sigma_e: float | Sequence[float] | None = None,
    bias: float | Sequence[float] = 1.0,
    nside: int = 1024,
    lmax: int | None = None,
    dx: float = 200.0,
    zmax: float = 3.5,
    limber: bool = True,
    shear: Literal["gamma", "reduced"] = "gamma",
    shell_transform: Literal["lognormal", "gaussian"] = "lognormal",
    conditioning: ExternalFieldConditioning | RealSkyConditioning | None = None,
    tomo_bin_col: str | None = "TOM_BIN_ID",
    response_path: str | Path | None = None,
    psf_cols: tuple[str, str] = ("e1_PSF", "e2_PSF"),
    alpha: float | Sequence[float] | Mapping[int | str, float] = 0.0,
    beta: float | Sequence[float] | Mapping[int | str, float] = 0.0,
    psf_residual_cols: tuple[str, str] | None = None,
    psf_residual_map: str
    | Path
    | tuple[np.ndarray, np.ndarray]
    | np.ndarray
    | None = None,
    pol_factor: int = -1,
    workers: int = 1,
    nthreads: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Unified entry point for Rungs 2, 3, and 4 catalogues.

    Selects mock-sampled sources (``source_placement='mock'``) or real-catalogue
    source painting (``source_placement='data'``) with explicit ``shape_noise``
    (``'rotated' | 'drawn' | 'none'``), ``shear`` (``'gamma' | 'reduced'``),
    optional per-bin ``(alpha, beta)`` PSF leakage injection (for
    ``source_placement='data'``), and optional Rung-4 ``conditioning``.
    """
    _validate_placement_and_noise(source_placement, shape_noise)
    if source_placement == "mock":
        if _has_nonzero_coeff(alpha) or _has_nonzero_coeff(beta):
            raise ValueError(
                "PSF leakage injection (alpha, beta) requires source_placement='data'"
            )
        if mask_path is None or n_arcmin2 is None:
            raise ValueError("source_placement='mock' requires mask_path and n_arcmin2")
        return generate_sampled_catalogue(
            output_path,
            nz_path=nz_path,
            mask_path=mask_path,
            cache_dir=cache_dir,
            seed=seed,
            n_arcmin2=n_arcmin2,
            sigma_e=sigma_e,
            bias=bias,
            cosmology=cosmology,
            nside=nside,
            lmax=lmax,
            dx=dx,
            zmax=zmax,
            limber=limber,
            shape_noise=shape_noise,
            shear=shear,
            shell_transform=shell_transform,
            conditioning=conditioning,
            pol_factor=pol_factor,
            workers=workers,
            nthreads=nthreads,
            overwrite=overwrite,
            maps_output_dir=maps_dir,
        )

    # source_placement == "data" (Rung 3 catalogue twin, or Rung 4 painted)
    if input_catalogue is None:
        raise ValueError("source_placement='data' requires input_catalogue")
    if maps_dir is None:
        raise ValueError("source_placement='data' requires maps_dir")
    maps_path = Path(maps_dir)
    resolved_lmax = 2 * nside if lmax is None else int(lmax)
    expected_cond_mode = None if conditioning is None else conditioning.mode
    if (maps_path / "kappa_alm.npz").exists():
        maps_meta_file = maps_path / "maps.json"
        if maps_meta_file.exists():
            saved_meta = json.loads(maps_meta_file.read_text())
            saved_cfg = saved_meta.get("config", {})
            checks = {
                "seed": (saved_cfg.get("seed"), seed),
                "nside": (saved_cfg.get("nside"), nside),
                "lmax": (saved_meta.get("lmax"), resolved_lmax),
                "shell_transform": (saved_meta.get("shell_transform"), shell_transform),
                "conditioning_mode": (
                    saved_meta.get("conditioning_mode"),
                    expected_cond_mode,
                ),
            }
            diffs = {
                k: f"saved={v[0]!r} != requested={v[1]!r}"
                for k, v in checks.items()
                if v[0] != v[1]
            }
            if diffs:
                raise ValueError(
                    f"Existing maps_dir {maps_path} does not match request ({diffs}); "
                    "pass a fresh maps_dir or call paint_catalogue directly to reuse a sky."
                )
    else:
        config = GlassMockConfig.from_cosmology(
            cosmology,
            nside=nside,
            harmonic_lmax=resolved_lmax,
            seed=seed,
            dx=dx,
            zmax=zmax,
            limber=limber,
            nz_path=str(nz_path),
        )
        generate_lensing_maps(
            config,
            maps_path,
            cache_dir,
            workers=workers,
            write_maps=False,
            shell_transform=shell_transform,
            conditioning=conditioning,
        )
    return paint_catalogue(
        input_catalogue,
        output_path,
        maps_path,
        seed,
        tomo_bin_col=tomo_bin_col,
        response_path=response_path,
        psf_cols=psf_cols,
        alpha=alpha,
        beta=beta,
        psf_residual_cols=psf_residual_cols,
        psf_residual_map=psf_residual_map,
        shape_noise=shape_noise,
        sigma_e=sigma_e,
        shear=shear,
        pol_factor=pol_factor,
        nthreads=nthreads,
        overwrite=overwrite,
    )


def measure_catalogue_to_sacc(
    catalogue_path: str | Path,
    nz_path: str | Path,
    output_sacc: str | Path | None = None,
    *,
    template_sacc: str | Path | None = None,
    nside_cl: int = 1024,
    n_ell_bins: int = 32,
    ell_power: float = 0.5,
    ell_binning: str = "powspace",
    theta_min: float = 1.0,
    theta_max: float = 250.0,
    nbins_xi: int = 20,
    compute_xi: bool = True,
    compute_pseudo_cl: bool = True,
    compute_cosebis: bool = True,
    cosebis_nmodes: int = 20,
    cosebis_scale_cut: tuple[float, float] = (12.0, 83.0),
    integration_grid: tuple[float, float, int] = (0.08, 300.0, 1000),
    e1_col: str = "e1",
    e2_col: str = "e2",
    ra_col: str = "RA",
    dec_col: str = "Dec",
    w_col: str = "w_des",
    tomo_bin_col: str = "TOM_BIN_ID",
    pol_factor: int = -1,
    num_threads: int | None = None,
    b_target: float = 0.05,
) -> dict[str, Any]:
    """Measure tomographic ``xi_pm``, ``pseudo-C_ell``, and ``COSEBIs`` into SACC.

    Uses the exact UNIONS ``sp_validation`` estimators:
    - catalogue-based NaMaster ``NmtFieldCatalog`` with ``make_namaster_bin``
      and exact ``bandpower_window_from_workspace``;
    - TreeCorr ``GGCorrelation`` on reporting and fine integration grids;
    - ``sp_validation.b_modes.cosebis_operator`` on the fine integration grid;
    - assembled with ``sp_validation.cosmo_val.sacc_writers`` and ``sacc_io``.
    """
    import pymaster as nmt
    import sacc
    import treecorr

    from .. import b_modes, blinding
    from .. import sacc_io as sio
    from ..cosmo_val import sacc_writers as sw
    from ..io import read_catalogue
    from ..pseudo_cl import make_namaster_bin, pseudo_cl_geometry

    t0 = time.perf_counter()
    num_threads = default_threads() if num_threads is None else int(num_threads)

    nz_arr = np.loadtxt(nz_path)
    z_grid = nz_arr[:, 0]
    nbins = nz_arr.shape[1] - 1
    nz_dict = {b: (z_grid, nz_arr[:, b + 1]) for b in range(nbins)}

    import h5py

    cat_p = Path(catalogue_path)
    if not cat_p.is_file() or not h5py.is_hdf5(cat_p):
        raise ValueError(
            f"measure_catalogue_to_sacc only accepts mock HDF5 catalogues with "
            f"attrs['is_mock'] == True (got {catalogue_path}); real catalogues "
            "must be measured through the blinded cosmo_val pipeline."
        )
    with h5py.File(cat_p, "r") as hf:
        if not bool(hf.attrs.get("is_mock", False)):
            raise ValueError(
                f"Refusing to measure {catalogue_path} without HDF5 attribute "
                "is_mock=True (prevents writing unblinded real-data statistics)."
            )

    cols = [ra_col, dec_col, e1_col, e2_col, w_col, tomo_bin_col]
    cat = read_catalogue(str(catalogue_path), columns=cols)
    bin_id = np.asarray(cat[tomo_bin_col], dtype=int)
    ra_all = np.asarray(cat[ra_col], dtype=float)
    dec_all = np.asarray(cat[dec_col], dtype=float)
    e1_all = np.asarray(cat[e1_col], dtype=float)
    e2_all = np.asarray(cat[e2_col], dtype=float)
    w_all = np.asarray(cat[w_col], dtype=float)

    per_bin = {}
    for b in range(nbins):
        sel = bin_id == (b + 1)
        per_bin[b] = {
            "ra": ra_all[sel],
            "dec": dec_all[sel],
            "e1": e1_all[sel],
            "e2": e2_all[sel],
            "w": w_all[sel],
        }
    del cat, ra_all, dec_all, e1_all, e2_all, w_all, bin_id

    pairs = [(i, j) for i in range(nbins) for j in range(i, nbins)]
    meta = {
        "catalogue_version": Path(catalogue_path).stem,
        "origin": f"sp_validation.mocks.toolbox.measure_catalogue_to_sacc ({catalogue_path})",
    }

    parts_by_name: dict[str, sacc.Sacc] = {}
    results: dict[str, Any] = {"pairs": pairs, "timings": {}}

    # 1. Real-space xi_pm (reporting) and optional COSEBIs (integration)
    if compute_xi or compute_cosebis:
        t_xi = time.perf_counter()
        tc_cats = {
            b: treecorr.Catalog(
                ra=per_bin[b]["ra"],
                dec=per_bin[b]["dec"],
                g1=per_bin[b]["e1"],
                g2=per_bin[b]["e2"],
                w=per_bin[b]["w"],
                ra_units="degrees",
                dec_units="degrees",
            )
            for b in range(nbins)
        }
        if compute_xi:
            xi_pairs = []
            xi_vars = []
            bin_size_rep = float(np.log(theta_max / theta_min) / nbins_xi)
            slop_rep = b_target / bin_size_rep
            for i, j in pairs:
                gg = treecorr.GGCorrelation(
                    min_sep=theta_min,
                    max_sep=theta_max,
                    nbins=nbins_xi,
                    sep_units="arcmin",
                    bin_slop=slop_rep,
                    num_threads=num_threads,
                )
                if i == j:
                    gg.process(tc_cats[i])
                else:
                    gg.process(tc_cats[i], tc_cats[j])
                xi_pairs.append(
                    (
                        (i, j),
                        {
                            "theta": gg.meanr,
                            "theta_nom": gg.rnom,
                            "xip": gg.xip,
                            "xim": gg.xim,
                            "npairs": gg.npairs,
                            "weight": gg.weight,
                        },
                    )
                )
                xi_vars.append(np.concatenate([gg.varxip, gg.varxim]))
            parts_by_name["xi"] = sw.xi_pairs_to_sacc(
                nz_dict,
                meta,
                xi_pairs,
                grid="reporting",
                variances=np.concatenate(xi_vars),
            )
            results["xi_pairs"] = xi_pairs

        if compute_cosebis:
            min_i, max_i, n_i = integration_grid
            bin_size_int = float(np.log(max_i / min_i) / n_i)
            slop_int = b_target / bin_size_int
            cosebi_pairs = []
            cosebi_vars = []
            for i, j in pairs:
                gg_int = treecorr.GGCorrelation(
                    min_sep=min_i,
                    max_sep=max_i,
                    nbins=n_i,
                    sep_units="arcmin",
                    bin_slop=slop_int,
                    num_threads=num_threads,
                )
                if i == j:
                    gg_int.process(tc_cats[i])
                else:
                    gg_int.process(tc_cats[i], tc_cats[j])
                op = b_modes.cosebis_operator(
                    gg_int.meanr,
                    gg_int.left_edges,
                    gg_int.right_edges,
                    cosebis_scale_cut,
                    cosebis_nmodes,
                )
                xi_vec = np.concatenate([gg_int.xip, gg_int.xim])
                eb = op @ xi_vec
                en, bn = eb[:cosebis_nmodes], eb[cosebis_nmodes:]
                # Diagonal variance proxy if no analytic integration covariance supplied
                var_xi = np.concatenate([gg_int.varxip, gg_int.varxim])
                cov_eb = (op * var_xi[None, :]) @ op.T
                cov_eb[:cosebis_nmodes, cosebis_nmodes:] = 0.0
                cov_eb[cosebis_nmodes:, :cosebis_nmodes] = 0.0
                cosebi_pairs.append(((i, j), {"En": en, "Bn": bn}))
                cosebi_vars.append(np.diag(cov_eb))
            parts_by_name["cosebis"] = sw.cosebis_to_sacc(
                nz_dict,
                meta,
                cosebi_pairs,
                cosebis_scale_cut,
                covariance=np.diag(np.concatenate(cosebi_vars)),
            )
            results["cosebi_pairs"] = cosebi_pairs
        results["timings"]["xi_and_cosebis_s"] = time.perf_counter() - t_xi

    # 2. Harmonic pseudo-Cl (catalogue-based NaMaster, matching v2.0.0.yaml)
    if compute_pseudo_cl:
        t_cl = time.perf_counter()
        lmin, lmax, b_lmax = pseudo_cl_geometry(nside_cl)
        b_nmt = make_namaster_bin(
            lmin, lmax, b_lmax, ell_binning, n_ell_bins=n_ell_bins, power=ell_power
        )
        ell_eff = b_nmt.get_effective_ells()
        nmt_fields = {}
        noise_coupled = {}
        for b in range(nbins):
            d = per_bin[b]
            ra_pos = np.where(d["ra"] < 0, d["ra"] + 360.0, d["ra"])
            nmt_fields[b] = nmt.NmtFieldCatalog(
                positions=[ra_pos, d["dec"]],
                weights=d["w"],
                field=[d["e1"], pol_factor * d["e2"]],
                lmax=b_lmax,
                lmax_mask=b_lmax,
                spin=2,
                lonlat=True,
            )
            # NmtFieldCatalog already subtracts the zero-lag auto-pair noise bias
            # inside compute_coupled_cell(f, f); record the coupled noise floor
            # Nf = sum(w^2 (e1^2 + e2^2)) / (2 * 4pi) separately as a diagnostic.
            nf_scalar = (
                0.5
                * float(np.sum((d["w"] ** 2) * (d["e1"] ** 2 + d["e2"] ** 2)))
                / (4.0 * np.pi)
            )
            nl = np.zeros((4, b_lmax + 1), dtype=float)
            nl[0, 2:] = nf_scalar
            nl[3, 2:] = nf_scalar
            noise_coupled[b] = nl

        cl_pairs = []
        cl_noise_decoupled = {}
        for i, j in pairs:
            wsp = nmt.NmtWorkspace.from_fields(nmt_fields[i], nmt_fields[j], b_nmt)
            # Exact parity with sp_validation.pseudo_cl.get_pseudo_cls_catalog:
            # NmtFieldCatalog removes the self-pair shot/shape noise automatically.
            cl_c = nmt.compute_coupled_cell(nmt_fields[i], nmt_fields[j])
            cl_dec = wsp.decouple_cell(cl_c)
            if i == j:
                cl_noise_decoupled[i] = wsp.decouple_cell(noise_coupled[i])
            cl_pairs.append(
                (
                    (i, j),
                    {
                        "ell_eff": ell_eff,
                        "cl_all": cl_dec,
                        "cl_coupled": cl_c,
                        "wsp": wsp,
                    },
                )
            )
        # Diagonal placeholder covariance unless replaced from template_sacc below.
        n_cl_pts = len(cl_pairs) * 3 * len(ell_eff)
        parts_by_name["pseudo_cl"] = sw.pseudo_cl_to_sacc(
            nz_dict,
            meta,
            cl_pairs,
            covariance=np.eye(n_cl_pts) * 1e-18,
        )
        results["cl_pairs"] = cl_pairs
        results["cl_noise_decoupled"] = cl_noise_decoupled
        results["timings"]["pseudo_cl_s"] = time.perf_counter() - t_cl

    # Assemble in canonical UNIONS SACC order: xi, pseudo_cl, cosebis.
    parts = [
        parts_by_name[k] for k in ("xi", "pseudo_cl", "cosebis") if k in parts_by_name
    ]
    assembled = sw.assemble_analysis_sacc(parts)

    # Optionally transplant matching covariance blocks from a survey template SACC.
    if template_sacc is not None:
        tmpl = sacc.Sacc.load_fits(str(template_sacc))
        if tmpl.covariance is not None:
            from .noiseless import _extract_covariance_submatrix

            def _dp_group_key(dp) -> tuple:
                return (
                    dp.data_type,
                    dp.tracers,
                    dp.tags.get("grid"),
                    dp.tags.get("theta_min"),
                    dp.tags.get("theta_max"),
                )

            tmpl_map: dict[tuple, list[int]] = {}
            for idx_t, dp_t in enumerate(tmpl.data):
                tmpl_map.setdefault(_dp_group_key(dp_t), []).append(idx_t)
            assem_map: dict[tuple, list[int]] = {}
            for idx_a, dp_a in enumerate(assembled.data):
                assem_map.setdefault(_dp_group_key(dp_a), []).append(idx_a)

            mismatches = []
            for key, idxs_a in assem_map.items():
                idxs_t = tmpl_map.get(key)
                if idxs_t is None or len(idxs_t) != len(idxs_a):
                    mismatches.append(
                        (key, len(idxs_a), None if idxs_t is None else len(idxs_t))
                    )
            if mismatches:
                raise ValueError(
                    f"template_sacc {template_sacc} layout does not match measured SACC: {mismatches[:5]}"
                )
            tmpl_idx_for_assem = np.empty(len(assembled.data), dtype=int)
            for key, idxs_a in assem_map.items():
                idxs_t = tmpl_map[key]
                for ia, it in zip(idxs_a, idxs_t, strict=True):
                    dp_a = assembled.data[ia]
                    dp_t = tmpl.data[it]
                    for tag in ("n", "ell", "theta"):
                        if tag in dp_a.tags or tag in dp_t.tags:
                            va, vt = dp_a.tags.get(tag), dp_t.tags.get(tag)
                            if va is None or vt is None:
                                raise ValueError(
                                    f"template_sacc coordinate tag {tag!r} missing for {key}"
                                )
                            if tag == "n":
                                if int(va) != int(vt):
                                    raise ValueError(
                                        f"template_sacc COSEBI mode mismatch for {key}: {va} != {vt}"
                                    )
                            elif not np.isclose(
                                float(va), float(vt), rtol=5e-2, atol=1e-6
                            ):
                                raise ValueError(
                                    f"template_sacc {tag!r} mismatch for {key}: "
                                    f"measured={va} vs template={vt}"
                                )
                    tmpl_idx_for_assem[ia] = it
            blocks = _extract_covariance_submatrix(tmpl.covariance, tmpl_idx_for_assem)
            assembled.covariance = None
            assembled = sio.assemble_covariance(assembled, blocks)
            results["covariance_source"] = str(template_sacc)

    if output_sacc is not None:
        out_path = Path(output_sacc)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sio.save(assembled, str(out_path), blind=blinding.NONE)
        results["output_sacc"] = str(out_path)

    results["sacc"] = assembled
    results["timings"]["total_s"] = time.perf_counter() - t0
    return results
