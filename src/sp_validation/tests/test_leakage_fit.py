"""Known-answer test of the PSF-leakage fit: synthetic τ = α ρ_a + β ρ_b + η ρ_c + c
with noisy τ and noisy ρ templates recovers the injected parameters, with errors
that cover them."""

import json

import numpy as np

from sp_validation import leakage_fit

THETA = np.array([0.04, 1.4, -0.8, 2e-3, -1e-3])  # alpha, beta, eta, c1, c2
NAMES = ["alpha", "beta", "eta", "c1", "c2"]
NBIN, NREAL = 20, 400


def _setup():
    t = np.geomspace(1, 250, NBIN)
    rho = [a * t**-s for a, s in ((1.0, 0.6), (0.5, 0.9), (0.3, 0.4))]
    noisy = np.stack([np.concatenate([r, np.roll(r, k) * 0.5, r[::-1] * 0.2])
                      for k, r in enumerate(rho)], axis=-1)
    const = np.zeros((3 * NBIN, 2))
    const[:NBIN, 0] = 1.0
    const[NBIN : 2 * NBIN, 1] = 1.0
    design = np.concatenate([noisy, const], axis=-1)
    lag = np.subtract.outer(np.arange(3 * NBIN), np.arange(3 * NBIN))
    corr = 0.5 ** np.abs(lag)
    scale = 0.02 * np.concatenate([t**-0.5] * 3)
    v0 = corr * np.outer(scale, scale)
    w = np.zeros((3, 3, 3 * NBIN, 3 * NBIN))
    for b in range(3):
        w[b, b] = 0.5 * v0
    return design, v0, w


def _pulls(method):
    design, v0, w = _setup()
    rng = np.random.default_rng(7)
    pulls, chi2 = [], []
    for _ in range(NREAL):
        x = design.copy()
        for b in range(3):
            x[:, b] += rng.multivariate_normal(np.zeros(len(v0)), w[b, b])
        tau = design @ THETA + rng.multivariate_normal(np.zeros(len(v0)), v0)
        f = leakage_fit.fit(tau, x, v0, w, method)
        pulls.append((f["theta"] - THETA) / f["sigma"])
        chi2.append(f["chi2"])
    return np.array(pulls), np.array(chi2), len(v0) - len(THETA)


def test_lsq_recovers_injected_leakage_with_calibrated_errors():
    pulls, chi2, dof = _pulls("lsq")
    assert np.all(np.abs(pulls.mean(0)) < 0.15)
    assert np.all(np.abs(pulls.std(0) - 1) < 0.1)
    assert abs(chi2.mean() - dof) < 3


def test_gls_errors_miss_the_template_noise():
    pulls, chi2, dof = _pulls("gls")
    assert pulls[:, 1].std() > 1.3  # beta, whose template noise dominates
    assert chi2.mean() > dof + 10


def test_cli_writes_one_json(tmp_path):
    design, v0, w = _setup()
    tau = design @ THETA
    path = tmp_path / "inputs.npz"
    np.savez(path, bin1__tau=tau, bin1__design=design, bin1__params=NAMES,
             bin1__v0=v0, bin1__w=w)
    leakage_fit.main([str(path), "--method", "lsq", "--out", str(tmp_path / "f.json")])
    out = json.loads((tmp_path / "f.json").read_text())
    rec = out["samples"]["bin1"]
    assert out["method"] == "lsq" and rec["dof"] == 3 * NBIN - 5
    assert np.allclose([rec[n] for n in NAMES], THETA, rtol=1e-6, atol=1e-9)
    assert rec["pte"] > 0.99
