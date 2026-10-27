"""Expected-return model.

    mu_i = rf + k * composite_z_i * sigma_i + w_em * earnings_momentum_z_i + w_ts * trend_strength_z_i

``k`` is calibrated at each rebalance so that the highest-scoring candidate maps to
``top_target`` (default 18%). The cross-section is rank-preserving in composite
score within equal-volatility buckets; the output is a tilt for the optimizer,
not a forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def expected_returns(
    composite: pd.Series,
    vol_ann: pd.Series,
    earnings_momentum: pd.Series | None,
    trend_strength: pd.Series | None,
    rf: float,
    top_target: float = 0.18,
    earnings_momentum_weight: float = 0.02,
    trend_strength_weight: float = 0.03,
) -> pd.Series:
    idx = composite.index
    z = composite.astype(float)
    sig = vol_ann.reindex(idx).astype(float).fillna(vol_ann.median() if len(vol_ann.dropna()) else 0.25)
    em = (earnings_momentum.reindex(idx).astype(float).fillna(0.0) if earnings_momentum is not None else pd.Series(0.0, index=idx))
    ts = (trend_strength.reindex(idx).astype(float).fillna(0.0) if trend_strength is not None else pd.Series(0.0, index=idx))
    raw = z * sig
    extra = earnings_momentum_weight * em + trend_strength_weight * ts
    # calibrate k so the best name lands on top_target
    top = raw.max()
    if np.isfinite(top) and top > 1e-9:
        k = (top_target - rf - extra[raw.idxmax()]) / top
        k = float(np.clip(k, 0.05, 2.0))
    else:
        k = 0.5
    mu = rf + k * raw + extra
    return mu.astype(float)
