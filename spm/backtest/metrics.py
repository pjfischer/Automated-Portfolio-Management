"""Performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.empty:
        return float("nan")
    growth = float((1 + r).prod())
    years = len(r) / TRADING_DAYS
    return growth ** (1 / years) - 1 if years > 0 and growth > 0 else float("nan")


def ann_vol(returns: pd.Series) -> float:
    return float(returns.dropna().std() * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, rf_daily: pd.Series | float = 0.0) -> float:
    ex = returns - (rf_daily.reindex(returns.index).fillna(0.0) if isinstance(rf_daily, pd.Series) else rf_daily)
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def sortino(returns: pd.Series, rf_daily: pd.Series | float = 0.0) -> float:
    ex = returns - (rf_daily.reindex(returns.index).fillna(0.0) if isinstance(rf_daily, pd.Series) else rf_daily)
    down = ex[ex < 0]
    dd = np.sqrt((down**2).mean()) if len(down) else 0.0
    return float(ex.mean() / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    eq = (1 + returns.fillna(0.0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def calmar(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return float(cagr(returns) / abs(mdd)) if mdd < 0 else float("nan")


def monthly_win_rate(returns: pd.Series) -> float:
    m = (1 + returns).resample("ME").prod() - 1
    return float((m > 0).mean()) if len(m) else float("nan")


def beta_alpha(returns: pd.Series, bench: pd.Series, rf_daily: pd.Series | float = 0.0) -> tuple[float, float]:
    df = pd.concat([returns, bench], axis=1, keys=["s", "b"]).dropna()
    if len(df) < 20:
        return float("nan"), float("nan")
    rf = rf_daily.reindex(df.index).fillna(0.0) if isinstance(rf_daily, pd.Series) else rf_daily
    s = df["s"] - rf
    b = df["b"] - rf
    cov = np.cov(s, b)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else float("nan")
    alpha = (s.mean() - beta * b.mean()) * TRADING_DAYS
    return float(beta), float(alpha)


def summarize(returns: pd.Series, rf_annual: pd.Series | float = 0.0, bench: pd.Series | None = None, turnover_total: float | None = None, trade_pnls: pd.Series | None = None) -> dict:
    r = returns.dropna()
    rf_daily = (rf_annual / TRADING_DAYS) if isinstance(rf_annual, pd.Series) else rf_annual / TRADING_DAYS
    years = len(r) / TRADING_DAYS
    out = {
        "CAGR": cagr(r),
        "AnnVol": ann_vol(r),
        "Sharpe": sharpe(r, rf_daily),
        "Sortino": sortino(r, rf_daily),
        "MaxDrawdown": max_drawdown(r),
        "Calmar": calmar(r),
        "MonthlyWinRate": monthly_win_rate(r),
        "TotalReturn": float((1 + r).prod() - 1),
        "Years": years,
    }
    if turnover_total is not None and years > 0:
        out["AnnualTurnover"] = turnover_total / years
    if trade_pnls is not None and len(trade_pnls):
        out["TradeWinRate"] = float((trade_pnls > 0).mean())
        out["AvgTradePnl"] = float(trade_pnls.mean())
    if bench is not None:
        beta, alpha = beta_alpha(r, bench, rf_daily)
        out["Beta"] = beta
        out["Alpha"] = alpha
        b = bench.reindex(r.index).dropna()
        out["ExcessCAGR"] = out["CAGR"] - cagr(b)
    return out


def yearly_table(returns: pd.Series, bench: pd.Series | None = None) -> pd.DataFrame:
    y = (1 + returns).groupby(returns.index.year).prod() - 1
    df = pd.DataFrame({"strategy": y})
    if bench is not None:
        b = bench.reindex(returns.index).fillna(0.0)
        df["benchmark"] = (1 + b).groupby(b.index.year).prod() - 1
        df["excess"] = df["strategy"] - df["benchmark"]
    df.index.name = "year"
    return df.round(4)
