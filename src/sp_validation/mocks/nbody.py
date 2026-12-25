"""3x2pt catalogues of a :class:`sp_validation.cloe.survey.Survey` on the N-body
skies of Takahashi et al. (2017, arXiv:1706.01472): lenses in simulated halos,
sources sheared by ray-traced maps.

What these skies have and the lognormal ones of :mod:`.threextwopt` do not:
nonlinear and nonlocal galaxy bias, satellites, redshift-space distortions,
lensed lens positions, and nonlinear matter nobody here modelled. Steps, with
the survey's recipe holding a block ``nbody``::

    python -m sp_validation.mocks.nbody hod        RECIPE --real 0 --out hod.json
    python -m sp_validation.mocks.nbody sources    RECIPE --real 0 --out shear_0.npz
    python -m sp_validation.mocks.nbody lenses     RECIPE --real 0 --hod hod.json --out lenses_0.npz
    python -m sp_validation.mocks.nbody catalogues RECIPE --shear shear_0.npz --lenses lenses_0.npz \\
        --galaxies sources.npz --copy 0 --seed 1 --out S.npz --lenses-out L.npz

``nbody`` holds ``path`` (a directory of ``r000``, ``r001``, ... with the public
files, and ``linear_matter_pk.txt``), ``copies`` (a json of rotations placing the
footprint on the sphere, :func:`copies`), and optionally ``nside``, ``alpha_max``,
``scatter``, ``resolution_ell``, and the switches ``rsd``, ``magnification``
and ``reduced_shear``.

**Sources.** Source planes stand every 150 Mpc/h. A source bin's shear is the sum of
the planes' maps with the weights that give each matter shell the lensing power it
has for the bin's n(z) (:func:`plane_weights`). The maps damp C_ell by
``1 / (1 + (ell/ell_res)^2)`` with ``ell_res = 1.6 nside`` (their equation 5); the
harmonic coefficients are divided by its root. They are painted on real galaxies as
:func:`.threextwopt.sources` does.

**Lenses.** Host halos get central and satellite galaxies from
``narcissus.galaxies.clustering.populate_halos_hod``, at the halos' lensed
positions (public to the pixel, :func:`spread_in_pixels`) and with their peculiar
velocities. In each lens bin and matter shell (one simulation snapshot) the
occupation has the recipe's linear bias, by Tinker et al. (2010), and at least the bin's density there (:func:`occupation`); the galaxies are then
thinned to n(z) in observed redshift. The satellite slope is
``alpha_max`` unless the halos the simulation resolves are too biased for that,
where it falls until the bias fits. Numbers per halo mass are those the catalogues
hold, averaged over the skies given to ``hod``, never fitted sky by sky, which
would remove the density fluctuations the sky is there to provide.
"""

import argparse
import json
from pathlib import Path

import numpy as np

#: The simulations' cosmology (flat, massless neutrinos).
COSMOLOGY = dict(Omega_m=0.279, Omega_b=0.046, h=0.7, n_s=0.97, sigma8=0.82)
#: Thickness of a matter shell and spacing of the source planes [Mpc/h].
SHELL = 150.0
#: Slope of the matter power where the shears of the nearest shells have theirs.
SLOPE = -1.5
#: The halo file: one count, then these columns, one after the other.
COLUMNS = (
    ("id", "<i4"),
    ("pid", "<i4"),
    ("m_vir", "<f4"),
    ("m200b", "<f4"),
    ("m200c", "<f4"),
    ("m500c", "<f4"),
    ("m2500c", "<f4"),
    ("r_vir", "<f4"),
    ("r_s", "<f4"),
    ("z", "<f4"),
    ("r", "<f4"),
    ("v_r", "<f4"),
    ("theta_i", "<f4"),
    ("phi_i", "<f4"),
    ("theta_s", "<f4"),
    ("phi_s", "<f4"),
    ("ipix", "<i8"),
    ("multi", "<i2"),
    ("plane", "<i2"),
    ("snapshot", "<i2"),
)
#: Room above a bin's density for the imaging regions' step and magnification.
SLACK = 1.2
C_KMS = 299792.458
LOG_MASS = np.arange(10.0, 16.0, 0.02)  # edges, log10 M200b [Msun/h]


def settings(survey):
    out = dict(
        nside=4096,
        alpha_max=1.0,
        scatter=0.3,
        lmax=8192,
        rsd=True,
        magnification=True,
        reduced_shear=False,
    )
    out.update(survey["nbody"])
    out.setdefault("resolution_ell", 1.6 * out["nside"])
    return out


# ---- the public files ------------------------------------------------------------ #
def _file(cfg, real, kind):
    nres = int(np.log2(cfg["nside"]))
    name = {
        "halo": f"skyhalo_nres{nres}r{real:03d}.halo",
    }.get(kind, f"allskymap_nres{nres}r{real:03d}.zs{kind}.mag.dat")
    return Path(cfg["path"]) / f"r{real:03d}" / name


def plane_map(path, field):
    """``kappa``, ``gamma1``, ``gamma2`` or ``omega`` of a source plane (RING), in
    the file's sign; one Fortran record per field, as at nside 4096 and below."""
    head = np.fromfile(path, "<i4", 2)
    npix = 12 * int(head[1]) ** 2
    j = ("kappa", "gamma1", "gamma2", "omega").index(field)
    return np.memmap(path, "<f4", "r", offset=24 + j * (4 * npix + 8), shape=(npix,))


def halo_columns(path, names, stop=None):
    """Columns of the first ``stop`` halos, which are ordered by matter shell."""
    n = int(np.fromfile(path, "<i4", 1)[0])
    out, offset = {}, 4
    for name, kind in COLUMNS:
        if name in names:
            out[name] = np.memmap(path, kind, "r", offset=offset, shape=(n,))[:stop]
        offset += n * np.dtype(kind).itemsize
    return out


# ---- distances --------------------------------------------------------------------- #
_Z = np.linspace(0, 6, 60001)


def _hubble(z):
    om = COSMOLOGY["Omega_m"]
    return np.sqrt(om * (1 + z) ** 3 + 1 - om)


def _distance_table():
    f = C_KMS / 100 / _hubble(_Z)
    return np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(_Z))]


_CHI = _distance_table()


def distance(z):
    """Comoving distance [Mpc/h]."""
    return np.interp(z, _Z, _CHI)


def redshift(chi):
    return np.interp(chi, _CHI, _Z)


def shell_distance(shell):
    """Where the ray tracing puts matter shell ``shell`` (from 1): its middle [Mpc/h].
    Narcissus's Born and ray-traced sums with these distances reproduce the public
    maps (its ``validation/validate_raytrace.py``)."""
    return SHELL * (np.asarray(shell, float) - 0.5)


# ---- sources ------------------------------------------------------------------------- #
def lensing_kernel(z, nz, n_shell, n=60):
    """What ``sum_k w_k (1 - chi_l / chi_k)`` must be on each matter shell for the
    planes' maps to have the shear power of ``nz``.

    The simulation multiplies a shell's overdensity by the efficiency at the shell's
    middle, and inside a shell matter counts by its volume, as chi^2 (checked
    against its public shell densities to 3e-4). The real weight, chi (1 + z) times
    the efficiency, varies across the shell. The two get the same power
    for P(k) ~ k^:data:`SLOPE`."""
    nz = nz / np.trapezoid(nz, z)
    chi_s = np.maximum(distance(z), 1e-3)
    x, wx = np.polynomial.legendre.leggauss(n)
    out = np.empty(n_shell)
    for i in range(n_shell):
        middle = shell_distance(i + 1)
        chi = middle + SHELL * x / 2
        eff = np.trapezoid(nz * np.clip(1 - chi[:, None] / chi_s, 0, None), z, axis=1)
        real = chi * (1 + redshift(chi)) * eff
        simulated = chi**2 / (wx / 2 @ chi**2) * middle * (1 + redshift(middle))
        power = wx * chi ** (-2 - SLOPE)
        out[i] = np.sqrt((power @ real**2) / (power @ simulated**2))
    return out


def plane_weights(z, nz, n_plane):
    """The source planes' weights that give ``nz`` its :func:`lensing_kernel` on
    every shell. Some are negative, up to 0.2, on the nearest planes."""
    shell = np.arange(1, n_plane + 1)
    kernel = np.clip(1 - shell_distance(shell)[:, None] / (SHELL * shell), 0, None)
    return np.linalg.solve(kernel, lensing_kernel(z, nz, n_plane))


def analyse(maps, spin, lmax, nthreads):
    """Harmonic coefficients (healpy's order) of RING maps ``(ncomp, npix)``."""
    import ducc0
    import healpy as hp

    base = ducc0.healpix.Healpix_Base(hp.npix2nside(maps.shape[1]), "RING")
    return ducc0.sht.pseudo_analysis(
        map=maps,
        spin=spin,
        lmax=lmax,
        nthreads=nthreads,
        maxiter=5,
        epsilon=1e-6,
        **base.sht_info(),
    )[0]


def shear_alms(survey, real, nthreads):
    """``(n_source, 2, nalm)`` E and B coefficients of the source bins' shear, in the
    convention of :func:`.painted.shear_alm`, and the planes' weights."""
    import healpy as hp

    from .painted import shear_alm

    cfg = settings(survey)
    top = max(
        survey.z[np.flatnonzero(survey.nz[f"l{i}"])[-1]] for i in range(survey.n_source)
    )
    n_plane = int(np.ceil(distance(top) / SHELL))
    weights = np.array(
        [
            plane_weights(survey.z, survey.nz[f"l{i}"], n_plane)
            for i in range(survey.n_source)
        ]
    )
    npix = 12 * cfg["nside"] ** 2
    shear = np.zeros((survey.n_source, 2, npix), np.float32)
    kappa = np.zeros((survey.n_source, 12 * 512**2))
    for k in range(n_plane):
        path = _file(cfg, real, k + 1)
        kap = np.array(plane_map(path, "kappa"))
        low = hp.ud_grade(kap, 512)
        for c, field in enumerate(("gamma1", "gamma2")):
            g = np.array(plane_map(path, field))
            if cfg["reduced_shear"]:
                g /= 1 - kap
            for i in np.flatnonzero(weights[:, k]):
                shear[i, c] += np.float32(weights[i, k]) * g
        kappa += weights[:, k, None] * low
        print(f"plane {k + 1} of {n_plane}", flush=True)
    ell = np.arange(cfg["lmax"] + 1.0)
    undamp = np.sqrt(1 + (ell / cfg["resolution_ell"]) ** 2)
    out = []
    for i in range(survey.n_source):
        eb = analyse(shear[i], 2, cfg["lmax"], nthreads)
        expected = shear_alm(hp.map2alm(kappa[i], lmax=256))
        e = hp.resize_alm(
            np.ascontiguousarray(eb[0], complex), cfg["lmax"], cfg["lmax"], 256, 256
        )
        r = hp.alm2cl(e, expected)[20:] / np.sqrt(
            hp.alm2cl(e)[20:] * hp.alm2cl(expected)[20:]
        )
        if abs(r.mean()) < 0.95:
            raise ValueError(f"shear and convergence correlate by {r.mean():.3f}")
        sign = np.sign(r.mean())
        out.append([hp.almxfl(sign * x, undamp).astype(np.complex64) for x in eb])
    return dict(alm=np.array(out), weights=weights)


# ---- lenses -------------------------------------------------------------------------- #
def tinker_bias(path, log_mass, z):
    """Linear bias of halos of ``log_mass`` (log10 M200b [Msun/h]) at ``z``
    (Tinker et al. 2010, Delta = 200), on the simulations' own linear P(k)."""
    om = COSMOLOGY["Omega_m"]
    k, pk = np.loadtxt(path).T[:2]
    radius = (3 * 10**log_mass / (4 * np.pi * 2.77536627e11 * om)) ** (1 / 3)
    x = k * radius[:, None]
    window = np.where(x < 1e-2, 1 - x**2 / 10, 3 * (np.sin(x) - x * np.cos(x)) / x**3)
    var = np.trapezoid(pk * window**2 * k**3 / (2 * np.pi**2), np.log(k), axis=1)

    def growth(z):
        a = np.linspace(1e-4, 1 / (1 + z), 4000)
        e = np.sqrt(om / a**3 + 1 - om)
        return e[-1] * np.trapezoid((a * e) ** -3.0, a)

    nu = 1.686 / (np.sqrt(var) * growth(z) / growth(0.0))
    y = np.log10(200)
    t = np.exp(-((4 / y) ** 4))
    a = 0.44 * y - 0.88
    return (
        1
        - (1 + 0.24 * y * t) * nu**a / (nu**a + 1.686**a)
        + 0.183 * nu**1.5
        + (0.019 + 0.107 * y + 0.19 * t) * nu**2.4
    )


def occupation(density, bias, need, target, *, scatter=0.3, alpha_max=1.0):
    """The occupation ``{log10_m_min, log10_m1, alpha, density, bias, satellites}``
    with bias ``target`` and at least the density ``need`` [(h/Mpc)^3].

    ``density`` and ``bias`` are the halos' in the bins of :data:`LOG_MASS`. A halo has a
    central with probability ``[1 + erf(log10(M / M_min) / scatter)] / 2`` and
    then ``(M / M_1)^alpha`` satellites on average. ``alpha`` is the largest value up
    to ``alpha_max`` that reaches the bias."""
    from scipy.special import erf

    x = (LOG_MASS[1:] + LOG_MASS[:-1]) / 2
    floor = x[np.argmax(density > 0)]
    m_min = np.arange(floor - 0.5, 14.5, 0.01)
    central = 0.5 * (1 + erf((x - m_min[:, None]) / scatter)) * density
    n_c, b_c = central.sum(1), central @ bias
    best = None
    for alpha in np.arange(alpha_max, 0.04, -0.05):
        sat = central * 10 ** (alpha * (x - 13))
        n_s, b_s = sat.sum(1), (sat @ bias)
        amp = np.clip(need - n_c, 0, None) / n_s  # M_1 = 10^13 amp^(-1/alpha)
        total = n_c + amp * n_s
        b = (b_c + amp * b_s) / total
        i = int(np.argmin(np.abs(b - target)))
        if best is None or abs(b[i] - target) < abs(best["bias"] - target) - 1e-3:
            log_m1 = 13 - np.log10(amp[i]) / alpha if amp[i] > 0 else 99.0
            best = dict(
                log10_m_min=float(m_min[i]),
                log10_m1=float(log_m1),
                alpha=float(alpha),
                density=float(total[i]),
                bias=float(b[i]),
                satellites=float(amp[i] * n_s[i] / total[i]),
            )
        if abs(best["bias"] - target) < 0.01:
            break
    return best


def lens_density(survey, i, z):
    """Comoving density [(h/Mpc)^3] of lens bin ``i`` at ``z``."""
    nz = np.interp(z, survey.z, survey.nz[f"g{i}"], left=0, right=0)
    chi = np.maximum(distance(z), 1.0)
    return survey.density(f"g{i}") * nz * _hubble(z) * 100 / C_KMS / chi**2


def shells_of(survey, i):
    """The matter shells (from 1) that lens bin ``i`` reaches."""
    z = survey.z[survey.nz[f"g{i}"] > 1e-4 * survey.nz[f"g{i}"].max()]
    lo, hi = distance(z[0]), distance(z[-1])
    return range(int(lo // SHELL) + 1, int(np.ceil(hi / SHELL)) + 1)


def fit_occupations(survey, reals):
    """{lens bin: {shell: :func:`occupation`}} on the mean halo counts of ``reals``."""
    cfg = settings(survey)
    n_shell = max(max(shells_of(survey, i)) for i in range(survey.n_lens))
    counts = np.zeros((n_shell, len(LOG_MASS) - 1))
    for real in reals:
        h = halo_columns(_file(cfg, real, "halo"), ("pid", "m200b", "plane"))
        stop = np.searchsorted(h["plane"], n_shell, "right")
        host = np.asarray(h["pid"][:stop]) == -1
        mass = np.log10(np.maximum(h["m200b"][:stop][host], 1.0))
        plane = h["plane"][:stop][host]
        for s in range(n_shell):
            counts[s] += np.histogram(mass[plane == s + 1], LOG_MASS)[0]
    edge = SHELL * np.arange(n_shell + 1)
    volume = 4 * np.pi / 3 * np.diff(edge**3) * len(reals)
    middle = (LOG_MASS[1:] + LOG_MASS[:-1]) / 2
    out = {}
    for i in range(survey.n_lens):
        out[str(i)] = {}
        for s in shells_of(survey, i):
            z = redshift(np.linspace(edge[s - 1], edge[s], 200)[1:])
            bias = tinker_bias(
                Path(cfg["path"]) / "linear_matter_pk.txt",
                middle,
                redshift(edge[s] - SHELL / 2),
            )
            out[str(i)][str(s)] = occupation(
                counts[s - 1] / volume[s - 1],
                bias,
                SLACK * lens_density(survey, i, z).max(),
                survey["lenses"]["bias"][i],
                scatter=cfg["scatter"],
                alpha_max=cfg["alpha_max"],
            )
    return out


def spread_in_pixels(theta, phi, nside, rng):
    """Points drawn uniformly in the pixels of ``nside`` that hold ``(theta, phi)``. The
    public halos' lensed positions are the centers of the maps' pixels, 0.86 arcmin
    apart, and such a grid makes the pair counts of narrow separation bins oscillate."""
    import healpy as hp

    fine = 256
    child = rng.integers(fine**2, size=len(theta))
    pixel = hp.ang2pix(nside, theta, phi, nest=True)
    return hp.pix2ang(nside * fine, pixel * fine**2 + child, nest=True)


def region_step(survey):
    """(n_lens, n_region) density of the imaging regions; ones without them."""
    regions = survey["lenses"].get("regions")
    return np.ones((survey.n_lens, 1)) if regions is None else np.asarray(regions)


def full_sky_lenses(survey, real, hod):
    """Lens galaxies over the whole sphere, denser than the survey's by the largest
    regional step, and per bin the share whose thinning probability passed one."""
    import healpy as hp
    import jax
    from narcissus.cosmology.theory import Cosmology
    from narcissus.galaxies.clustering import populate_halos_hod

    cfg = settings(survey)
    c = COSMOLOGY
    cosmo = Cosmology(
        omega_m=c["Omega_m"],
        omega_b=c["Omega_b"],
        h=c["h"],
        n_s=c["n_s"],
        sigma_8=c["sigma8"],
        A_s=None,
        m_nu=0.0,
    )
    names = ("pid", "m200b", "z", "v_r", "plane")
    names += ("theta_i", "phi_i") if cfg["magnification"] else ("theta_s", "phi_s")
    theta, phi = names[-2:]
    halos = halo_columns(_file(cfg, real, "halo"), names)
    step = region_step(survey)
    rng = np.random.default_rng([real, 11])
    out = dict(ra=[], dec=[], bin=[], z=[], central=[])
    over = np.zeros(survey.n_lens)
    for s in sorted({int(s) for v in hod.values() for s in v}):
        rows = slice(*np.searchsorted(halos["plane"], [s, s + 1]))
        h = {k: np.asarray(v[rows]) for k, v in halos.items()}
        h = {k: v[h["pid"] == -1] for k, v in h.items()}
        h = {k: v.astype(float) if k in (theta, phi) else v for k, v in h.items()}
        kappa = None
        if cfg["magnification"]:
            h[theta], h[phi] = spread_in_pixels(
                h[theta], h[phi], cfg["nside"], np.random.default_rng([real, 12, s])
            )
            maps = [plane_map(_file(cfg, real, k), "kappa") for k in (s - 1, s) if k]
            kappa = [np.array(m) for m in maps]
        for i in range(survey.n_lens):
            o = hod[str(i)].get(str(s))
            if o is None:
                continue
            some = h["m200b"] > 10 ** (o["log10_m_min"] - 4 * cfg["scatter"])
            g = populate_halos_hod(
                np.degrees(h[phi][some]) % 360,
                90 - np.degrees(h[theta][some]),
                h["z"][some],
                h["m200b"][some] / c["h"],
                cosmo,
                jax.random.PRNGKey(1000 * real + 20 * s + i),
                log10_m_min=o["log10_m_min"] - np.log10(c["h"]),
                sigma_log10_m=cfg["scatter"],
                log10_m0=0.0,
                log10_m1=o["log10_m1"] - np.log10(c["h"]),
                alpha_sat=o["alpha"],
                v_rad=h["v_r"][some] / C_KMS,
            )
            z = np.asarray(g.z)
            if cfg["rsd"]:
                z = (1 + z) * (1 + np.asarray(g.v_los)) - 1
            keep = lens_density(survey, i, z) * step[i].max() / o["density"]
            if kappa is not None:
                pix = hp.ang2pix(cfg["nside"], g.ra, g.dec, lonlat=True)
                t = np.clip(distance(g.z) / SHELL - (s - 1), 0, 1)
                k = t * kappa[-1][pix]
                if len(kappa) == 2:
                    k = k + (1 - t) * kappa[0][pix]
                slope = survey.truth[f"mag_slope_{i}"]
                keep = keep * (1 - k) ** (-5 * slope)
            over[i] += np.sum(keep > 1)
            keep = rng.uniform(size=len(z)) < keep
            for name, x in (("ra", g.ra), ("dec", g.dec), ("central", g.central)):
                out[name].append(np.asarray(x)[keep])
            out["z"].append(z[keep].astype(np.float32))
            out["bin"].append(np.full(keep.sum(), i, np.int8))
        print(f"shell {s}: {sum(map(len, out['z']))} lenses so far", flush=True)
    out = {k: np.concatenate(v) for k, v in out.items()}
    return dict(out, over=over / np.bincount(out["bin"], minlength=survey.n_lens))


# ---- one footprint ---------------------------------------------------------------------- #
def copies(survey):
    """``(n, 3, 3)`` rotations: copy k of the survey sees at ``p`` the sky at ``R_k p``."""
    return np.array(json.loads(Path(settings(survey)["copies"]).read_text()))


def lenses(survey, sky, footprint, rotation, seed):
    """The lenses of a full sky that fall in the rotated footprint, thinned by its
    coverage and by the imaging regions' densities."""
    import healpy as hp

    from .painted import rotate_positions
    from .threextwopt import _region

    rng = np.random.default_rng([seed, 1])
    ra, dec, _ = rotate_positions(sky["ra"], sky["dec"], np.asarray(rotation).T)
    nside = hp.npix2nside(len(footprint))
    p = footprint[hp.ang2pix(nside, ra, dec, lonlat=True)].astype(float)
    rows = np.flatnonzero(p > 0)
    ra, dec, b, p = ra[rows], dec[rows], sky["bin"][rows], p[rows]
    step = region_step(survey)
    if step.shape[1] > 1:
        p *= step[b, _region(survey, ra, dec)] / step.max(1)[b]
    keep = rng.uniform(size=len(p)) < p
    return dict(
        ra=ra[keep],
        dec=dec[keep],
        bin=b[keep],
        w=np.ones(keep.sum(), np.float32),
        z=sky["z"][rows][keep],
    )


def sources(survey, alm, galaxies, rotation, seed, nthreads):
    """The survey's galaxies with their shapes turned at random and sheared by the
    rotated sky (E and B), declared ``blind: none``. ``g1, g2`` are the shear each was
    given."""
    from .painted import evaluate_rotated, paint_shear

    rng = np.random.default_rng([seed, 3])
    out = {k: galaxies[k] for k in ("ra", "dec", "w", "bin")}
    e1, e2, true1, true2 = (np.empty(len(out["ra"]), np.float32) for _ in range(4))
    for i in range(survey.n_source):
        r = np.flatnonzero(galaxies["bin"] == i)
        g1, g2 = evaluate_rotated(
            alm[i].astype(complex),
            galaxies["ra"][r],
            galaxies["dec"][r],
            rotation,
            epsilon=1e-6,
            nthreads=nthreads,
        )
        p = paint_shear(
            galaxies["e1"][r], galaxies["e2"][r], (np.zeros(len(r)), g1, g2), rng
        )
        e1[r], e2[r] = p["e1"], p["e2"]
        true1[r], true2[r] = p["g1_true"], p["g2_true"]
    return dict(out, e1=e1, e2=e2, g1=true1, g2=true2, blind="none")


def main(argv=None):
    from sp_validation import measure_3x2pt as m3
    from sp_validation.cloe.survey import Survey

    from .lightcone import default_threads
    from .threextwopt import declare

    ap = argparse.ArgumentParser(prog="python -m sp_validation.mocks.nbody")
    ap.add_argument("step", choices=("hod", "sources", "lenses", "catalogues"))
    ap.add_argument("recipe")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--real", type=int, nargs="+", default=[0])
    ap.add_argument("--copy", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    for name in ("hod", "shear", "lenses", "galaxies", "lenses-out"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--model", help="a variation in the recipe's `models`")
    ap.add_argument(
        "--blind", default="none", help="catalogues: the throwaway blind they declare"
    )
    a = ap.parse_args(argv)
    survey = Survey.load(a.recipe, a.model)
    if a.step == "hod":
        a.out.write_text(json.dumps(fit_occupations(survey, a.real), indent=1))
    elif a.step == "sources":
        np.savez(a.out, **shear_alms(survey, a.real[0], default_threads()))
    elif a.step == "lenses":
        hod = json.loads(Path(a.hod).read_text())
        np.savez(a.out, **full_sky_lenses(survey, a.real[0], hod))
    else:
        rotation = copies(survey)[a.copy]
        lens = lenses(
            survey, m3.load(a.lenses), survey.lens_footprint(), rotation, a.seed
        )
        np.savez(a.lenses_out, **lens)
        src = sources(
            survey,
            np.load(a.shear)["alm"],
            m3.load(a.galaxies),
            rotation,
            a.seed,
            default_threads(),
        )
        np.savez(a.out, **declare(src, a.blind))


if __name__ == "__main__":
    main()
