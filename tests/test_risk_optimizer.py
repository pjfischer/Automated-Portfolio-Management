"""Covariance parity with sklearn and optimizer constraint satisfaction."""

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf

from spm.config import load_config
from spm.optimize.max_sharpe_gpu import batched_max_sharpe, feasible_sizes, optimize_max_sharpe
from spm.risk.covariance import annualised_cov


def test_ledoit_wolf_matches_sklearn():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.02, (252, 15))
    C, shrink = annualised_cov(R, "ledoit_wolf")
    ref, shrink_ref = ledoit_wolf(R)
    assert abs(shrink - shrink_ref) < 1e-6
    assert np.allclose(C / 252, ref, atol=1e-12)
    assert np.linalg.eigvalsh(C).min() > 0


def test_feasible_sizes_respects_weight_bounds():
    # 15% cap means at least 7 names are needed to be fully invested
    assert feasible_sizes(5, 10, 0.05, 0.15, 20) == [7, 8, 9, 10]
    assert feasible_sizes(5, 10, 0.05, 0.25, 20) == [5, 6, 7, 8, 9, 10]


def _problem(n=12, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    cov = A @ A.T / n * 0.04 + np.eye(n) * 0.02
    mu = rng.uniform(0.04, 0.2, n)
    names = [f"S{i}" for i in range(n)]
    sectors = pd.Series([["Tech", "Health", "Energy", "Fin"][i % 4] for i in range(n)], index=names)
    return pd.Series(mu, index=names), pd.DataFrame(cov, index=names, columns=names), sectors


def test_optimizer_satisfies_constraints():
    cfg = load_config()
    mu, cov, sectors = _problem()
    res = optimize_max_sharpe(mu, cov, 0.02, sectors, cfg)
    w = res.weights
    lo, hi = cfg.optimizer.min_weight, cfg.optimizer.max_weight
    assert cfg.optimizer.min_names <= len(w) <= cfg.optimizer.max_names
    assert abs(w.sum() - 1) < 1e-6
    assert (w >= lo - 1e-6).all() and (w <= hi + 1e-6).all()
    for s, e in res.sector_exposure.items():
        assert e <= cfg.risk.sector_caps.get(s, cfg.risk.sector_caps["default"]) + 1e-3
    assert res.n_subsets > 0


def test_optimizer_forces_must_hold():
    cfg = load_config()
    mu, cov, sectors = _problem(seed=3)
    worst = mu.idxmin()
    res = optimize_max_sharpe(mu, cov, 0.02, sectors, cfg, must_hold=[worst])
    assert worst in res.weights.index


def test_turnover_penalty_reduces_turnover():
    cfg = load_config()
    mu, cov, sectors = _problem(seed=5)
    base = optimize_max_sharpe(mu, cov, 0.02, sectors, cfg)
    # perturb mu so the unconstrained optimum would move, then compare turnover
    mu2 = mu * (1 + 0.3 * np.sin(np.arange(len(mu))))
    cfg_free = load_config(overrides={"optimizer": {"turnover_penalty": 0.0}})
    cfg_pen = load_config(overrides={"optimizer": {"turnover_penalty": 3.0}})
    free = optimize_max_sharpe(mu2, cov, 0.02, sectors, cfg_free, current_weights=base.weights)
    pen = optimize_max_sharpe(mu2, cov, 0.02, sectors, cfg_pen, current_weights=base.weights)
    assert pen.turnover <= free.turnover + 1e-9


@pytest.mark.skipif(not __import__("spm.accel", fromlist=["GPU"]).GPU, reason="GPU required")
def test_cuda_kernel_matches_torch_reference():
    import torch

    mu, cov, sectors = _problem(n=10, seed=7)
    onehot = pd.get_dummies(sectors).values.astype(float)
    caps = np.full(onehot.shape[1], 0.3)
    args = (mu.values, cov.values, 0.02, [7, 8], 0.05, 0.15, onehot, caps, None, 0.0, [])
    m1, W1, o1, s1, v1 = batched_max_sharpe(*args, steps=150, backend="cuda")
    m2, W2, o2, s2, v2 = batched_max_sharpe(*args, steps=150, backend="torch", device=torch.device("cpu"))
    assert m1.shape == m2.shape
    assert np.corrcoef(o1, o2)[0, 1] > 0.999
    assert o1.argmax() == o2.argmax()
    assert np.abs(W1 - W2).max() < 5e-3
