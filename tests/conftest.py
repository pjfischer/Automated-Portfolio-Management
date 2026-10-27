import numpy as np
import pandas as pd
import pytest

from spm.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def synthetic_prices():
    """Synthetic adjusted-close panel: 600 days x 30 tickers with drift differences."""
    rng = np.random.default_rng(42)
    n_days, n = 600, 30
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    drift = rng.normal(0.0004, 0.0006, n)
    vol = rng.uniform(0.01, 0.03, n)
    rets = rng.normal(drift, vol, size=(n_days, n))
    px = 100 * np.cumprod(1 + rets, axis=0)
    cols = [f"T{i:02d}" for i in range(n)]
    close = pd.DataFrame(px, index=dates, columns=cols)
    volume = pd.DataFrame(rng.uniform(1e6, 5e6, size=(n_days, n)), index=dates, columns=cols)
    return close, volume
