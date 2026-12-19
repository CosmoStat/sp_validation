"""Generate a narcissus mock source catalogue.

Thin CLI wrapper around the generation core in ``sp_validation.mocks.lightcone``:
this script owns argument parsing, mask downgrade, galaxy sampling (via
``narcissus.galaxies.clustering.sample_galaxies``), and FITS catalogue I/O.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import time

import camb
import fitsio
import healpy as hp
import numpy as np
from tqdm import tqdm

from sp_validation.mocks.lightcone import (
    MockConfig,
    build_camb_params,
    build_shells,
    camb_sigma8,
    default_threads,
    downgrade_mask,
    ensure_positive_definite,
    generate_convergence,
    ia_convergence,
    matter_shell_cls,
    shell_weights,
    solve_gaussian_spectra,
    validate_number_density,
    validate_shape_noise,
)


def _mask_cache_key(path_mask, nside):
    """Short content-and-path digest keying the downgraded mask cache."""
    h = hashlib.sha256()
    h.update(str(nside).encode())
    h.update(b"\0")
    h.update(os.path.abspath(path_mask).encode())
    h.update(b"\0")
    with open(path_mask, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _cls_cache_key(config, limber):
    """Short digest of cosmology, shell and limber settings keying the shell-Cl cache."""
    cfg_dict = dataclasses.asdict(config)
    cfg_dict.pop("seed", None)
    payload = {"config": cfg_dict, "limber": bool(limber)}
    raw = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _draw_intrinsic_ellipticity(count: int, sigma_e: float, rng: np.random.Generator):
    """Draw ``count`` intrinsic complex ellipticities ``|e| < 1`` from N(0, sigma_e^2)."""
    e1 = rng.normal(0.0, sigma_e, count)
    e2 = rng.normal(0.0, sigma_e, count)
    bad = e1 * e1 + e2 * e2 >= 1.0
    while np.any(bad):
        n_bad = int(np.sum(bad))
        e1[bad] = rng.normal(0.0, sigma_e, n_bad)
        e2[bad] = rng.normal(0.0, sigma_e, n_bad)
        bad = e1 * e1 + e2 * e2 >= 1.0
    return e1 + 1j * e2


def _apply_reduced_shear(ellip, kappa, g1, g2):
    """Seitz-Schneider composition of intrinsic ``ellip`` with reduced shear ``gamma/(1-kappa)``."""
    g = (g1 + 1j * g2) / (1.0 - kappa)
    return (ellip + g) / (1.0 + np.conj(g) * ellip)


def get_parser():
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Creates a weak lensing catalogue simulation using narcissus",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("-s", "--seed", help="Random seed", type=int, default=42)
    parser.add_argument("-N", "--number", help="Mock Number", type=int, default=0)
    parser.add_argument("-t", "--test", help="Test run", action="store_true")
    parser.add_argument("-cb", "--camb", help="get Camb C_ell", action="store_true")
    parser.add_argument(
        "-v", "--validation", help="Run some validation checks", action="store_true"
    )
    parser.add_argument(
        "-c",
        "--config",
        help="Path to the configuration file to generate the simulation",
        type=str,
        required=True,
    )

    return parser


class Sky:
    """Build a UNIONS narcissus mock from a :class:`MockConfig` + CLI args."""

    def __init__(self):
        parser = get_parser()
        args = parser.parse_args()

        yaml_config = args.config

        if args.test:
            print("[!!!] Running in test mode: ignore the configuration file [!!!]")
            if not os.path.exists("config/glass_mock/test_data/"):
                raise FileNotFoundError(
                    "The test must be run from the root of the repository."
                )
            if not os.path.exists("config/glass_mock/test_data/mask.fits"):
                raise FileNotFoundError(
                    "Check that you downloaded the test mask from the repository."
                )
            if not os.path.exists(
                "config/glass_mock/test_data/redshift_distribution.txt"
            ):
                raise FileNotFoundError(
                    "Check that you downloaded the test redshift distribution from the repository."
                )

            self.config = MockConfig(
                nside=32,
                seed=args.seed,
                n_arcmin2=0.0824,
                dx=120.0,
                zmax=0.5,
                sigma_e=0.26,
                ia_bias=None,
                mask_path="config/glass_mock/test_data/mask.fits",
                nz_path="config/glass_mock/test_data/redshift_distribution.txt",
                output_path="config/glass_mock/test_data",
                output_prefix="test",
            )
        else:
            self.config = MockConfig.from_yaml(yaml_config=yaml_config, seed=args.seed)

        self.config.check_consistency()

        self.test = args.test
        self.camb = args.camb
        self.validation = args.validation
        self.limber = self.config.limber

        self.number = args.number
        self.n_sim = str(args.number).zfill(5)
        self.sky_seed = int(
            np.random.SeedSequence([self.config.seed, self.number]).generate_state(1)[0]
        )
        self.rng = np.random.default_rng([self.config.seed, self.number])

        self.path_mask = self.config.mask_path
        self.path_nz = self.config.nz_path

        self.path = self.config.output_path
        self.prefix = self.config.output_prefix

        print("-" * 66)
        print(
            f"Creating a weak lensing catalogue narcissus simulation with NSide = {self.config.nside}"
        )
        print(f"Mock number: {self.number}")
        print(f"Random seed: {self.config.seed}")
        if self.test:
            print("[!] Running in test mode [!]")
        print("-" * 66)

        self.root = f"{self.path}/results"
        if not os.path.exists(self.root):
            os.makedirs(self.root)
            print("A new directory " + str(self.root) + " is created!")

        self.pars = build_camb_params(self.config)
        print("-" * 66)
        print("Parameters used for the simulation:")
        print(f"H0: {self.pars.H0}")
        print(f"omch2: {self.pars.omch2}")
        print(f"ombh2: {self.pars.ombh2}")
        print(f"n_s: {self.pars.InitPower.ns}")
        print(f"As: {self.pars.InitPower.As}")
        print(f"sigma_8: {camb_sigma8(self.pars)}")
        print(f"Omega_m: {self.pars.omegam}")
        print(f"ia_bias: {self.config.ia_bias}")
        print("-" * 66)
        print(f"number density: {self.config.n_arcmin2}")
        print(f"shape noise: {self.config.sigma_e}")
        print(f"galaxy bias: {self.config.bias}")
        print("-" * 66)

        self.z = None
        self.bin_nz = []
        self.ngal_per_bin = []
        self.camb_cls = None

    def read_mask(self):
        """Read the survey mask from the specified path."""
        key = _mask_cache_key(self.path_mask, self.config.nside)
        mask_file_name = f"{self.path}/mask_nside_{self.config.nside}_{key}.fits"
        if not os.path.isfile(mask_file_name):
            os.makedirs(self.path, exist_ok=True)
            mask = downgrade_mask(hp.read_map(self.path_mask), self.config.nside)
            hp.write_map(mask_file_name, mask, overwrite=True)
        else:
            mask = hp.read_map(mask_file_name).astype(np.float64)
        return mask

    def get_cl_matter_shells(self, shells):
        """Get the total-matter power spectrum for the simulation."""
        key = _cls_cache_key(self.config, self.limber)
        cls_path = f"{self.root}/cls_{self.config.nside}_limber_{self.limber}_{key}.npy"
        try:
            cls = np.load(cls_path)
        except FileNotFoundError:
            print(f"[!] cls file {cls_path} missing; computing matter cls ...")
            cls = matter_shell_cls(self.config, self.pars, shells, limber=self.limber)
            np.save(cls_path, cls)
            print("[!] Done.")
        return cls

    def read_redshift_distributions(self, shells):
        """Read the redshift distributions from the specified path."""
        nz = np.loadtxt(self.path_nz)
        nz = nz[nz[:, 0] <= self.config.zmax]
        self.z = nz[:, 0]

        dndz_cols = nz[:, 1:]
        per_bin_integral = np.trapezoid(dndz_cols, self.z.T, axis=0)
        assert np.isclose(per_bin_integral.sum(), 1.0, atol=1e-2), (
            f"Per bin integrals do not sum to one: {per_bin_integral.sum()}. "
            f"Integrals per bin: {per_bin_integral}"
        )

        for b in range(self.config.nbins):
            n_arcmin2 = (
                self.config.n_arcmin2[b]
                if isinstance(self.config.n_arcmin2, list)
                else self.config.n_arcmin2
            )
            dndz_b = dndz_cols[:, b] * n_arcmin2 / per_bin_integral[b]
            ngal_b = shell_weights(self.z, dndz_b, shells)
            self.ngal_per_bin.append(ngal_b)
            self.bin_nz.append(dndz_b)

    def galaxies_simulation(self):
        """Create a source catalogue from unwindowed narcissus mock maps.

        Matter shells are drawn with a sky seed derived from ``[seed, number]``
        from unwindowed total-matter ``delta_tot`` spectra; spin-2 shear is
        transformed at full HEALPix map bandwidth (``lmax = 3 * nside - 1``) so
        ``gamma`` and ``kappa`` carry consistent small-scale power inside
        reduced shear ``gamma / (1 - kappa)``.
        """
        import jax
        import jax.numpy as jnp
        from narcissus.fields.lensing import kappa_to_shear
        from narcissus.galaxies.clustering import sample_galaxies

        config = self.config
        sky_seed = getattr(
            self,
            "sky_seed",
            int(
                np.random.SeedSequence(
                    [config.seed, getattr(self, "number", 0)]
                ).generate_state(1)[0]
            ),
        )
        sky_config = dataclasses.replace(config, seed=sky_seed)
        shear_lmax = 3 * config.nside - 1
        nthreads = default_threads()

        mask = self.read_mask()
        shells = build_shells(config, self.pars)
        cls = self.get_cl_matter_shells(shells)

        gls = solve_gaussian_spectra(cls, ncorr=3, workers=nthreads)
        gls, _ = ensure_positive_definite(gls)
        self.read_redshift_distributions(shells)

        out_file = (
            f"{self.root}/{self.prefix}_glass_sim_{self.n_sim}_{config.nside}.fits"
        )

        fits = fitsio.FITS(out_file, "rw", clobber=True)
        fits.write(None)
        fits.create_table_hdu(
            names=[
                "RA",
                "Dec",
                "e1",
                "e2",
                "w",
                "n1",
                "n2",
                "TOM_BIN_ID",
                "TRUE_Z",
                "PHOTO_Z",
            ],
            formats=["D", "D", "E", "E", "D", "E", "E", "J", "D", "D"],
            extname="SOURCE_CATALOGUE",
        )
        cat_dtype = fits["SOURCE_CATALOGUE"].get_rec_dtype()[0]

        ngal_tot = 0
        c = 0
        print("Generating shell ", end="")
        for i, (delta_i, kappa_i) in tqdm(
            enumerate(
                generate_convergence(
                    sky_config, self.pars, shells, gls, ncorr=3, nthreads=nthreads
                )
            )
        ):
            if config.ia_bias is not None:
                kappa_i = kappa_i + ia_convergence(delta_i, shells[i], config)
            gamma_i = np.asarray(
                kappa_to_shear(
                    jnp.asarray(kappa_i),
                    lmax=shear_lmax,
                    nside=config.nside,
                    nthreads=nthreads,
                ),
                dtype=np.float64,
            )
            gamm1_i, gamm2_i = gamma_i[0], gamma_i[1]

            for b in range(config.nbins):
                ngal_bi = float(self.ngal_per_bin[b][i])
                if ngal_bi <= 0.0:
                    continue
                bias_b = (
                    config.bias[b] if isinstance(config.bias, list) else config.bias
                )
                sigma_e = (
                    config.sigma_e[b]
                    if isinstance(config.sigma_e, list)
                    else config.sigma_e
                )
                key_bi = jax.random.PRNGKey(int(self.rng.integers(0, 2**31 - 1)))
                gal_cat = sample_galaxies(
                    delta_i[None, :],
                    [shells[i]],
                    self.z,
                    self.bin_nz[b],
                    ngal_bi,
                    key_bi,
                    bias=bias_b,
                    visibility=mask,
                    nthreads=nthreads,
                )
                gal_count = int(gal_cat.ra.size)
                if gal_count == 0:
                    continue
                ngal_tot += gal_count
                gal_lon = np.mod(np.asarray(gal_cat.ra, dtype=np.float64), 360.0)
                gal_lat = np.asarray(gal_cat.dec, dtype=np.float64)
                gal_z = np.asarray(gal_cat.z, dtype=np.float64)
                gal_phz = np.clip(
                    gal_z + self.rng.normal(0.0, config.phz_sigma_0 * (1.0 + gal_z)),
                    0.0,
                    None,
                )
                gal_ellip = _draw_intrinsic_ellipticity(gal_count, sigma_e, self.rng)
                pix = hp.ang2pix(config.nside, gal_lon, gal_lat, lonlat=True)
                gal_she = _apply_reduced_shear(
                    gal_ellip, kappa_i[pix], gamm1_i[pix], gamm2_i[pix]
                )
                noise_she = gal_ellip

                catalogue = np.empty(gal_count, dtype=cat_dtype)
                catalogue["RA"] = gal_lon
                catalogue["Dec"] = gal_lat
                catalogue["e1"] = gal_she.real
                catalogue["e2"] = -gal_she.imag
                catalogue["w"] = np.ones_like(gal_lon)
                catalogue["n1"] = noise_she.real
                catalogue["n2"] = -noise_she.imag
                catalogue["TOM_BIN_ID"] = b + 1
                catalogue["TRUE_Z"] = gal_z
                catalogue["PHOTO_Z"] = gal_phz
                fits["SOURCE_CATALOGUE"].append(catalogue)

            c += 1

        print("[DONE] \n")
        print(f"Total number of galaxies sampled: {ngal_tot} using {c} z-shells")
        fits.close()
        print("Saved simulation to: ", out_file)

        if self.camb:
            print("-" * 66)
            print("Compute the associated theory power spectra...")
            self.get_camb_cls()
            print("-" * 66)

        if self.validation:
            print("-" * 66)
            self.run_validation_checks(out_file, mask)
            print("-" * 66)

    def get_camb_cls(self, sav=True):
        """Lensing C_ell from CAMB source windows for the mock n(z)."""
        if self.bin_nz is None or self.z is None:
            print("ERROR: run galaxies_simulation() first to populate n(z)")
            return None
        lmax = self.config.lmax
        sources = [
            camb.sources.SplinedSourceWindow(
                z=self.z, W=self.bin_nz[i], source_type="lensing"
            )
            for i in range(self.config.nbins)
        ]
        self.pars.SourceWindows = sources

        results = camb.get_results(self.pars)
        cl_camb = results.get_source_cls_dict(lmax=lmax, raw_cl=True)

        dic = {"ell": np.arange(lmax + 1)}
        for key in cl_camb:
            if "P" not in key:
                a, b = key.replace("W", "").replace("x", "-").split("-")
                dic[f"{int(a) - 1}-{int(b) - 1}"] = cl_camb[key]
        if sav:
            out = f"{self.root}/{self.prefix}_camb_cls_{self.n_sim}_{self.config.nside}.fits"
            fits = fitsio.FITS(out, "rw", clobber=True)
            fits.write(dic)
            print("Saved CAMB power spectra to: ", out)
            fits.close()
        self.camb_cls = dic
        return dic

    def run_validation_checks(self, out_file, mask):
        print("Running validation checks...")

        cat_mock = fitsio.FITS(out_file)["SOURCE_CATALOGUE"].read()
        validate_shape_noise(cat_mock)
        validate_number_density(cat_mock, mask)

        print("Validation checks completed.")


if __name__ == "__main__":
    print("Starting the simulation")
    start_time = time.time()
    new_sky = Sky()
    print("--- init %s seconds ---" % (time.time() - start_time))

    start_time = time.time()
    new_sky.galaxies_simulation()
    print("--- simulation %s seconds ---" % (time.time() - start_time))
