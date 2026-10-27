"""Per-date view of everything the rules engine needs (built by live CLI and backtest alike)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from spm.data.loader import MarketData
from spm.factors.engine import FactorPanel


@dataclass
class DayContext:
    date: pd.Timestamp
    scores: pd.Series  # composite score per ticker
    vol_ann: pd.Series
    eligible: pd.Series
    sectors: pd.Series
    close: pd.Series  # raw close (for MA comparison)
    adj_close: pd.Series  # adjusted close (entry prices / pnl)
    returns_window: pd.DataFrame  # trailing daily returns (cov_window x tickers)
    ma100: pd.Series
    rel_strength: pd.Series
    earnings_momentum: pd.Series
    trend_strength: pd.Series
    rf: float
    revenue_surprise: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    eps_surprise: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def build_context(
    md: MarketData,
    panel: FactorPanel,
    date: pd.Timestamp,
    cov_window: int,
    revenue_surprise: pd.Series | None = None,
    eps_surprise: pd.Series | None = None,
) -> DayContext:
    date = pd.Timestamp(date)
    idx = md.adj_close.index
    pos = idx.get_loc(date)
    lo = max(0, pos - cov_window)
    adj = md.adj_close.iloc[lo : pos + 1]
    rets = adj.pct_change(fill_method=None).iloc[1:]
    eps = eps_surprise
    if eps is None and "last_eps_surprise" in md.fundamentals:
        eps = md.fundamentals["last_eps_surprise"].loc[date]
    return DayContext(
        date=date,
        scores=panel.composite.loc[date],
        vol_ann=panel.vol_ann.loc[date],
        eligible=md.eligible.loc[date],
        sectors=md.sectors,
        close=md.close.loc[date],
        adj_close=md.adj_close.loc[date],
        returns_window=rets,
        ma100=panel.ma100.loc[date],
        rel_strength=panel.rel_strength.loc[date],
        earnings_momentum=panel.earnings_momentum.loc[date],
        trend_strength=panel.trend_strength.loc[date],
        rf=float(md.rf.loc[date]),
        revenue_surprise=revenue_surprise if revenue_surprise is not None else pd.Series(dtype=float),
        eps_surprise=eps if eps is not None else pd.Series(dtype=float),
    )
