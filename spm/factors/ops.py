"""Vectorised panel operations on (dates x tickers) arrays, written once for CuPy/NumPy."""

from __future__ import annotations

from spm.accel import xp

TRADING_DAYS = 252


def shift(a, n: int):
    """Shift rows forward by n (row t gets value from t-n); leading rows NaN."""
    out = xp.full_like(a, xp.nan)
    if n == 0:
        return a.copy()
    if n > 0:
        out[n:] = a[:-n]
    else:
        out[:n] = a[-n:]
    return out


def pct_change(px, periods: int = 1):
    prev = shift(px, periods)
    return px / prev - 1.0


def lagged_return(px, lookback: int, skip: int = 0):
    """Return from t-skip-lookback to t-skip (classic 12-1 style momentum)."""
    end = shift(px, skip)
    start = shift(px, skip + lookback)
    return end / start - 1.0


def _nan_cumsum(a):
    filled = xp.where(xp.isnan(a), 0.0, a)
    return xp.cumsum(filled, axis=0), xp.cumsum(~xp.isnan(a), axis=0)


def rolling_sum_count(a, window: int):
    """Rolling NaN-aware sum and valid count over ``window`` rows (inclusive of t)."""
    cs, cn = _nan_cumsum(a)
    s = cs - shift_zero(cs, window)
    n = cn - shift_zero(cn, window)
    return s, n


def shift_zero(a, n: int):
    out = xp.zeros_like(a)
    out[n:] = a[:-n]
    return out


def rolling_mean(a, window: int, min_periods: int | None = None):
    s, n = rolling_sum_count(a, window)
    mp = min_periods or window
    out = s / xp.where(n > 0, n, xp.nan)
    return xp.where(n >= mp, out, xp.nan)


def rolling_std(a, window: int, min_periods: int | None = None, ddof: int = 1):
    s, n = rolling_sum_count(a, window)
    s2, _ = rolling_sum_count(a * a, window)
    mp = min_periods or window
    nn = xp.where(n > ddof, n, xp.nan)
    var = (s2 - s * s / nn) / (nn - ddof)
    var = xp.where(var < 0, 0.0, var)
    out = xp.sqrt(var)
    return xp.where(n >= mp, out, xp.nan)


def rolling_vol_annualised(returns, window: int, min_periods: int | None = None):
    return rolling_std(returns, window, min_periods) * xp.sqrt(TRADING_DAYS)


def ewma_mean(a, halflife: float):
    """Exponentially weighted mean along rows (NaN treated as missing)."""
    lam = 0.5 ** (1.0 / halflife)
    out = xp.empty_like(a)
    num = xp.zeros(a.shape[1])
    den = xp.zeros(a.shape[1])
    for t in range(a.shape[0]):
        x = a[t]
        valid = ~xp.isnan(x)
        num = lam * num + xp.where(valid, x, 0.0)
        den = lam * den + valid
        out[t] = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), xp.nan)
    return out


def row_nanmean(a):
    m = ~xp.isnan(a)
    n = m.sum(axis=1, keepdims=True)
    s = xp.where(m, a, 0.0).sum(axis=1, keepdims=True)
    return xp.where(n > 0, s / xp.where(n > 0, n, 1), xp.nan), n


def row_nanstd(a, mean=None):
    if mean is None:
        mean, _ = row_nanmean(a)
    m = ~xp.isnan(a)
    n = m.sum(axis=1, keepdims=True)
    d = xp.where(m, a - mean, 0.0)
    var = (d * d).sum(axis=1, keepdims=True) / xp.where(n > 1, n - 1, xp.nan)
    return xp.sqrt(var)


def cross_sectional_zscore(a, mask=None, winsor_sigma: float = 3.0, min_names: int = 10):
    """Row-wise winsorised z-score. Cells outside ``mask`` are NaN in the output
    and excluded from the statistics."""
    x = a.astype(xp.float64, copy=True)
    x = xp.where(xp.isfinite(x), x, xp.nan)
    if mask is not None:
        x = xp.where(mask, x, xp.nan)
    mean, n = row_nanmean(x)
    std = row_nanstd(x, mean)
    std = xp.where(std > 0, std, xp.nan)
    if winsor_sigma:
        lo, hi = mean - winsor_sigma * std, mean + winsor_sigma * std
        x = xp.clip(x, lo, hi)
        mean, n = row_nanmean(x)
        std = row_nanstd(x, mean)
        std = xp.where(std > 0, std, xp.nan)
    z = (x - mean) / std
    return xp.where(n >= min_names, z, xp.nan)


def nanmean_stack(arrays: list):
    """Element-wise mean across a list of arrays, ignoring NaN."""
    st = xp.stack(arrays)
    m = ~xp.isnan(st)
    s = xp.where(m, st, 0.0).sum(axis=0)
    n = m.sum(axis=0)
    return xp.where(n > 0, s / xp.where(n > 0, n, 1), xp.nan)


def weighted_composite(factors: dict, weights: dict):
    """Weighted sum of factor z-scores with per-cell renormalisation over available factors."""
    names = [k for k in weights if k in factors and factors[k] is not None]
    if not names:
        raise ValueError("no factors available for composite")
    num = None
    den = None
    for k in names:
        f = factors[k]
        w = float(weights[k])
        valid = ~xp.isnan(f)
        term = xp.where(valid, f, 0.0) * w
        wmask = valid * w
        num = term if num is None else num + term
        den = wmask if den is None else den + wmask
    return xp.where(den > 0, num / xp.where(den > 0, den, 1.0), xp.nan)
