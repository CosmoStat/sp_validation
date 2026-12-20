"""S8 from pseudo-C_ell chains with the workspace's windows and the catalogue's.

    python chains.py <vector> <windows>

<vector> is `noiseless` (truth through the catalogue windows, which is what the
survey measures), `unleaked` (truth through the workspace windows) or `mocks`
(the mean of the 200 release-matched mocks); <windows> is `old` (workspace) or
`new` (catalogue), the ones the theory is put through. Runs sp_validation.cloe
(sp_validation#502) and Nautilus on C_ell^EE, 300 < l < 1600, four bins, 15
parameters, the release covariance and priors centred on the mocks' truth.
Writes chain_<vector>_<windows>.npz.
"""

import multiprocessing
import os
import sys

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import numpy as np
import sacc
from scipy.stats import truncnorm
from settings import MOCKS, OUT, PAIRS

TRUTH = dict(
    S8=0.8231408713507062,
    omch2=0.11869573964097965,
    ombh2=0.0224178568132,
    h=0.6766,
    n_s=0.9665,
    HMCode_logT_AGN=7.8,
)


def normal(low, high, mean, sigma):
    return truncnorm((low - mean) / sigma, (high - mean) / sigma, mean, sigma)


PRIOR = dict(
    S8=(0.1, 1.3),
    omch2=(0.051, 0.255),
    ombh2=normal(0.019, 0.026, 0.0224178568132, 0.00038),
    h=(0.64, 0.82),
    n_s=(0.84, 1.1),
    HMCode_logT_AGN=(7.3, 8.0),
    A_IA=normal(-5, 5, 0, 0.7),
    **{f"m_{i}": normal(-0.1, 0.1, 0, 0.014) for i in range(4)},
    **{f"delta_z_L_{i}": normal(-0.1, 0.1, 0, 0.018) for i in range(4)},
)


def likelihood(vector, windows):
    import jax.numpy as jnp

    from sp_validation.cloe import DataVector, Likelihood, cut

    template = sacc.Sacc.load_fits(str(MOCKS / "pack/RELEASE_MOCK_00001_tomo.sacc"))
    weights = np.load(OUT / "windows.npz")
    mean = np.load(MOCKS / "pack/means_200.npz")["mean"].mean(0)

    def build(which):
        s = template.copy()
        for p, (a, b) in enumerate(PAIRS):
            w = weights[which][p]
            window = sacc.BandpowerWindow(np.arange(len(w)), w)
            pair = (f"source_{a - 1}", f"source_{b - 1}")
            for i in s.indices("galaxy_shear_cl_ee", pair):
                s.data[i].tags["window"] = window
        for point, value in zip(s.data, mean):
            point.value = value
        s = cut(s, statistic="cl", shear=(300, 1600))
        return Likelihood(
            DataVector.from_sacc(s, statistic="cl"),
            list(PRIOR),
            fixed={"m_nu": 0.06, "eta_IA": 0.0},
        )

    like = build(windows)
    if vector != "mocks":
        source = build({"noiseless": "new", "unleaked": "old"}[vector])
        truth = source.params({name: TRUTH.get(name, 0.0) for name in PRIOR})
        like.data = np.asarray(source.model(jnp.asarray(truth)))
    return like


def start(vector, windows):
    global _loglike, _derived
    like = likelihood(vector, windows)
    _loglike = like.batched_loglike(chunk=16)
    _derived = like.batched_derived(chunk=16)


def evaluate(x):
    import jax.numpy as jnp

    x = jnp.asarray(x)
    return np.c_[np.asarray(_loglike(x)[0]), np.asarray(_derived(x))]


if __name__ == "__main__":
    from nautilus import Prior, Sampler

    vector, windows = sys.argv[1:3]
    workers = int(os.environ["WORKERS"])
    prior = Prior()
    for name, dist in PRIOR.items():
        prior.add_parameter(name, dist=dist)
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, start, (vector, windows)) as pool:

        def loglike(x):
            parts = [c for c in np.array_split(x, workers) if len(c)]
            out = np.concatenate(pool.map(evaluate, parts))
            return tuple(out.T)

        sampler = Sampler(
            prior,
            loglike,
            n_live=2000,
            n_batch=16 * workers,
            vectorized=True,
            pass_dict=False,
            seed=41,
            blobs_dtype=[("sigma8", float), ("S8_derived", float), ("Omega_m", float)],
        )
        sampler.run(n_eff=20000, verbose=False)
    x, logw, logl, blobs = sampler.posterior(return_blobs=True)
    np.savez(
        OUT / f"chain_{vector}_{windows}.npz",
        names=list(PRIOR),
        x=x,
        weight=np.exp(logw),
        logl=logl,
        Omega_m=blobs["Omega_m"],
    )
    w = np.exp(logw) / np.exp(logw).sum()
    s8 = w @ x[:, 0]
    sigma = np.sqrt(w @ (x[:, 0] - s8) ** 2)
    print(
        f"{vector} {windows}: S8 = {s8:.4f} ± {sigma:.4f}, "
        f"{(s8 - TRUTH['S8']) / sigma:+.2f} sigma from truth, "
        f"best chi2 {-2 * logl.max():.2f}, n_eff {sampler.n_eff:.0f}"
    )
