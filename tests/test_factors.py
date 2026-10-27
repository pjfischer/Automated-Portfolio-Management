"""GPU factor ops must match pandas reference implementations."""

import numpy as np
import pandas as pd

from spm.accel import to_device, to_host
from spm.factors import ops


def _close(a, b, tol=1e-8):
    a, b = np.asarray(a), np.asarray(b)
    m = np.isfinite(a) & np.isfinite(b)
    assert (np.isfinite(a) == np.isfinite(b)).mean() > 0.999
    assert np.allclose(a[m], b[m], atol=tol, rtol=1e-6)


def test_lagged_return_matches_pandas(synthetic_prices):
    close, _ = synthetic_prices
    px = to_device(close.values)
    got = to_host(ops.lagged_return(px, 126, 5))
    ref = close.shift(5) / close.shift(131) - 1
    _close(got, ref.values)


def test_rolling_vol_matches_pandas(synthetic_prices):
    close, _ = synthetic_prices
    rets = close.pct_change()
    got = to_host(ops.rolling_vol_annualised(to_device(rets.values), 60))
    ref = rets.rolling(60).std() * np.sqrt(252)
    _close(got, ref.values, tol=1e-7)


def test_rolling_mean_matches_pandas(synthetic_prices):
    close, _ = synthetic_prices
    got = to_host(ops.rolling_mean(to_device(close.values), 100, min_periods=80))
    ref = close.rolling(100, min_periods=80).mean()
    _close(got, ref.values, tol=1e-6)


def test_zscore_rows_have_zero_mean_unit_std(synthetic_prices):
    close, _ = synthetic_prices
    rets = close.pct_change(63)
    z = to_host(ops.cross_sectional_zscore(to_device(rets.values), None, winsor_sigma=3.0))
    valid = np.isfinite(z).all(axis=1)
    assert valid.sum() > 400
    assert np.allclose(np.nanmean(z[valid], axis=1), 0.0, atol=1e-9)
    assert np.allclose(np.nanstd(z[valid], axis=1, ddof=1), 1.0, atol=1e-6)
    assert np.nanmax(np.abs(z)) < 4.0  # winsorised at 3 sigma, then re-standardised


def test_zscore_respects_mask(synthetic_prices):
    close, _ = synthetic_prices
    x = to_device(close.values)
    mask = np.ones(close.shape, dtype=bool)
    mask[:, :10] = False
    z = to_host(ops.cross_sectional_zscore(x, to_device(mask, dtype=bool), 3.0))
    assert np.isnan(z[:, :10]).all()
    assert np.isfinite(z[:, 10:]).all()


def test_weighted_composite_renormalises_missing():
    a = to_device(np.array([[1.0, np.nan], [1.0, 1.0]]))
    b = to_device(np.array([[2.0, 2.0], [np.nan, 3.0]]))
    c = to_host(ops.weighted_composite({"a": a, "b": b}, {"a": 0.6, "b": 0.4}))
    assert np.isclose(c[0, 0], 0.6 * 1 + 0.4 * 2)
    assert np.isclose(c[0, 1], 2.0)  # only b available
    assert np.isclose(c[1, 0], 1.0)  # only a available
    assert np.isclose(c[1, 1], 0.6 * 1 + 0.4 * 3)
