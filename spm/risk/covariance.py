"""Covariance estimation. Array-module agnostic (CuPy on GPU, NumPy on CPU).

Small problems (the 20-name candidate set) run on NumPy: kernel-launch and
``eigh`` overhead on a 20x20 matrix dwarfs the arithmetic. Larger panels go to
the GPU.
"""

from __future__ import annotations

import numpy as np

from spm.accel import GPU, to_device, to_host
from spm.accel import xp as _xp_default

TRADING_DAYS = 252
SMALL_PROBLEM_ASSETS = 64


def _clean_returns(R, xp):
    """Replace NaN with column means (then zero) so every asset has full support."""
    R = xp.asarray(R, dtype=xp.float64)
    col_mean = xp.nanmean(R, axis=0)
    col_mean = xp.where(xp.isnan(col_mean), 0.0, col_mean)
    return xp.where(xp.isnan(R), col_mean[None, :], R)


def sample_cov(R, xp=_xp_default):
    R = _clean_returns(R, xp)
    Rc = R - R.mean(axis=0, keepdims=True)
    n = R.shape[0]
    return (Rc.T @ Rc) / max(n - 1, 1)


def ledoit_wolf_cov(R, xp=_xp_default):
    """Ledoit-Wolf (2004) shrinkage toward scaled identity; identical to
    ``sklearn.covariance.ledoit_wolf`` (the CPU reference used in tests)."""
    R = _clean_returns(R, xp)
    n, p = R.shape
    Rc = R - R.mean(axis=0, keepdims=True)
    S = (Rc.T @ Rc) / n
    mu = xp.trace(S) / p
    delta = S.copy()
    delta.flat[:: p + 1] -= mu
    delta2 = (delta**2).sum() / p
    X2 = Rc**2
    beta_ = ((X2.T @ X2).sum() / p) / n - (S**2).sum() / p
    beta = min(float(beta_ / n), float(delta2))
    shrink = beta / float(delta2) if float(delta2) > 0 else 0.0
    out = (1.0 - shrink) * S
    out.flat[:: p + 1] += shrink * mu
    return out, shrink


def ewma_cov(R, halflife: float, xp=_xp_default):
    R = _clean_returns(R, xp)
    n = R.shape[0]
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** xp.arange(n - 1, -1, -1, dtype=xp.float64)
    w = w / w.sum()
    mean = (w[:, None] * R).sum(axis=0, keepdims=True)
    Rc = R - mean
    return (Rc * w[:, None]).T @ Rc


def ensure_psd(C, eps: float = 1e-10, xp=_xp_default):
    """Clip negative eigenvalues; symmetrise."""
    C = 0.5 * (C + C.T)
    vals, vecs = xp.linalg.eigh(C)
    vals = xp.where(vals < eps, eps, vals)
    return (vecs * vals[None, :]) @ vecs.T


def _estimate(R, method: str, halflife: float, xp):
    shrink = 0.0
    if method == "ledoit_wolf":
        C, shrink = ledoit_wolf_cov(R, xp)
    elif method == "ewma":
        C = ewma_cov(R, halflife, xp)
    elif method == "sample":
        C = sample_cov(R, xp)
    else:
        raise ValueError(method)
    return ensure_psd(C, xp=xp) * TRADING_DAYS, float(shrink)


def annualised_cov(returns_window: np.ndarray, method: str = "ledoit_wolf", halflife: float = 60.0) -> tuple[np.ndarray, float]:
    """Annualised covariance (host array) for a (days x assets) window of daily returns."""
    arr = np.asarray(returns_window, dtype=np.float64)
    if not GPU or arr.shape[1] < SMALL_PROBLEM_ASSETS:
        C, s = _estimate(arr, method, halflife, np)
        return np.asarray(C), s
    C, s = _estimate(to_device(arr), method, halflife, _xp_default)
    return to_host(C), s


def correlation_from_cov(C: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(C), 1e-18, None))
    return C / np.outer(d, d)
