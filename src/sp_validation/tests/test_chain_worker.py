"""What a chain's worker process takes of the node it runs on."""

import os
import subprocess
import sys

import numpy as np

from sp_validation import blinding, sacc_io

#: A worker up to its first likelihood, which prints how many threads it holds. It keeps
#: to one core, since XLA's compiler has pools that follow the cores a process may use,
#: and tells whoever asks Python that the node has 32.
WORKER = """
import os, re, sys
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
os.cpu_count = lambda: 32
os.sched_getaffinity = lambda process: set(range(32))
from types import SimpleNamespace
from sp_validation.cloe import probe
from sp_validation.cloe.survey import Survey

fixed = dict(omch2=0.12, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06, HMCode_logT_AGN=7.7)
survey = Survey(
    dict(
        cosmology=dict(fixed, logA=3.0),
        probe=dict(engine="cosmopower_mead2020_feedback"),
        sources={},
    )
)
config = SimpleNamespace(
    probe=survey.probe(),
    data=SimpleNamespace(sacc=sys.argv[1], expect_blind="none"),
    scale_cuts={},
    sampled_parameters=["logA"],
    fixed_parameters=fixed,
    prune_parameters=False,
)
probe.loglike(probe.build_likelihood(config), dict(logA=3.0))
print(re.search("Threads:(.*)", open("/proc/self/status").read())[1])
"""


def test_a_worker_holds_few_threads_on_a_wide_node(tmp_path):
    """A chain has a worker per core, so pools as wide as the node in each of them
    would exhaust the user's process limit. NPROC tells XLA that the node has 32 cores."""
    z = np.arange(0.005, 2.0, 0.01)
    ell = np.arange(51.0)
    s = sacc_io.new_sacc([(z, np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2))])
    pair = ("source_0", "source_0")
    window = np.eye(51)[:, [20, 40]]
    sacc_io.add_cl(
        s, sacc_io.CL_EE, pair, [20, 40], [0, 0], window_ells=ell, window_weights=window
    )
    s.add_covariance(np.eye(2))
    sacc_io.save(s, tmp_path / "shear.sacc", blind=blinding.NONE)
    printed = subprocess.run(
        [sys.executable, "-c", WORKER, str(tmp_path / "shear.sacc")],
        env={**os.environ, "OMP_NUM_THREADS": "1", "NPROC": "32"},
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    assert int(printed.split()[-1]) < 20


def test_spawned_pool_worker_pins_itself_and_holds_few_threads(tmp_path):
    """A spawned multiprocessing pool worker calling ``probe.build_likelihood``
    pins its own core affinity and caps OpenBLAS/OMP/XLA threads before
    importing JAX, holding <20 OS threads without caller-side pinning."""
    z = np.arange(0.005, 2.0, 0.01)
    ell = np.arange(51.0)
    s = sacc_io.new_sacc([(z, np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2))])
    pair = ("source_0", "source_0")
    window = np.eye(51)[:, [20, 40]]
    sacc_io.add_cl(
        s, sacc_io.CL_EE, pair, [20, 40], [0, 0], window_ells=ell, window_weights=window
    )
    s.add_covariance(np.eye(2))
    sacc_io.save(s, tmp_path / "shear.sacc", blind=blinding.NONE)

    driver = """
import multiprocessing as mp, re, sys
from types import SimpleNamespace

def _worker(sacc_path):
    from sp_validation.cloe import probe
    from sp_validation.cloe.survey import Survey
    fixed = dict(omch2=0.12, ombh2=0.022, h=0.67, n_s=0.96, m_nu=0.06, HMCode_logT_AGN=7.7)
    survey = Survey(dict(cosmology=dict(fixed, logA=3.0), probe=dict(engine="cosmopower_mead2020_feedback"), sources={}))
    cfg = SimpleNamespace(
        probe=survey.probe(),
        data=SimpleNamespace(sacc=sacc_path, expect_blind="none"),
        scale_cuts={},
        sampled_parameters=["logA"],
        fixed_parameters=fixed,
        prune_parameters=False,
    )
    probe.loglike(probe.build_likelihood(cfg), dict(logA=3.0))
    return int(re.search(r"Threads:\\s*(\\d+)", open("/proc/self/status").read()).group(1))

if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        print(pool.apply(_worker, (sys.argv[1],)))
"""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "PJRT_NPROC",
            "XLA_FLAGS",
        )
    }
    driver_path = tmp_path / "spawn_driver.py"
    driver_path.write_text(driver)
    printed = subprocess.run(
        [sys.executable, str(driver_path), str(tmp_path / "shear.sacc")],
        env=clean_env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    assert int(printed.split()[-1]) < 20
