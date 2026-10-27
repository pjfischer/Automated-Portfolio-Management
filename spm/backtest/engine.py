"""Daily backtest engine. Runs the *same* rules module as the live CLI.

Conventions
-----------
* Decisions are made on the close of day t using information available at t
  (factor panel at t, fundamentals lagged by their availability date); trades
  fill at the adjusted close of t; returns accrue from t+1.
* Transaction cost: ``transaction_cost_bps`` per side on traded notional.
* Benchmark: buy-and-hold of ``data.benchmark`` (SPY).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spm.backtest import metrics as M
from spm.config import Config
from spm.data.loader import MarketData
from spm.factors.engine import FactorEngine, FactorPanel
from spm.portfolio.context import build_context
from spm.portfolio.rebalance import step
from spm.portfolio.state import PortfolioState

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    start: pd.Timestamp
    end: pd.Timestamp
    equity: pd.DataFrame  # strategy, benchmark (growth of 1)
    returns: pd.Series
    benchmark_returns: pd.Series
    trades: pd.DataFrame
    holdings: pd.DataFrame
    metrics: dict
    benchmark_metrics: dict
    yearly: pd.DataFrame
    n_rebalances: int
    n_exits: int
    n_harvests: int
    turnover_total: float
    timings: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)


def run_backtest(
    cfg: Config,
    md: MarketData,
    panel: FactorPanel | None = None,
    start: str | None = None,
    end: str | None = None,
    backend: str = "auto",
    progress: bool = False,
    use_fundamentals: bool = True,
) -> BacktestResult:
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    start = pd.Timestamp(start or cfg.backtest.start)
    end = pd.Timestamp(end or cfg.backtest.end)
    if panel is None:
        t0 = time.perf_counter()
        panel = FactorEngine(cfg).compute(md, use_fundamentals=use_fundamentals)
        timings["factors"] = time.perf_counter() - t0

    dates = md.dates[(md.dates >= start) & (md.dates <= end)]
    if len(dates) == 0:
        raise ValueError("no dates in backtest range")
    cost_rate = float(cfg.rebalance.transaction_cost_bps) / 1e4
    cov_window = int(cfg.risk.cov_window)
    adj = md.adj_close
    bench = md.benchmark.reindex(md.dates)
    state = PortfolioState()

    daily_ret = pd.Series(0.0, index=dates)
    bench_ret = bench.pct_change(fill_method=None).reindex(dates).fillna(0.0)
    trade_rows: list[pd.DataFrame] = []
    holding_rows: list[dict] = []
    n_reb = n_exit = n_harv = 0
    turnover_total = 0.0
    t_opt = 0.0
    all_idx = md.dates
    prev_pos = all_idx.get_loc(dates[0]) - 1

    for i, d in enumerate(dates):
        pos = all_idx.get_loc(d)
        # 1) accrue returns from previous close
        if not state.is_empty() and prev_pos >= 0:
            r = adj.iloc[pos] / adj.iloc[prev_pos] - 1.0
            daily_ret.iloc[i] = state.mark_to_market(r.fillna(0.0), d)
        prev_pos = pos
        # 2) decide
        ctx = build_context(md, panel, d, cov_window)
        t0 = time.perf_counter()
        dec = step(state, ctx, cfg, backend=backend)
        if dec.opt is not None:
            t_opt += dec.opt.timings.get("gpu_batch", 0.0) + dec.opt.timings.get("resolve", 0.0)
        if dec.trigger != "none":
            if dec.trigger in ("scheduled", "initial"):
                n_reb += 1
            n_exit += len(dec.exits)
            n_harv += len(dec.harvests)
            to = dec.turnover
            turnover_total += to
            cost = 2.0 * to * cost_rate
            if cost > 0:
                state.nav *= 1.0 - cost
                daily_ret.iloc[i] = (1.0 + daily_ret.iloc[i]) * (1.0 - cost) - 1.0
            if dec.trades is not None and len(dec.trades):
                tr = dec.trades[dec.trades["action"] != "HOLD"].copy()
                tr.insert(0, "date", d)
                tr["trigger"] = dec.trigger
                trade_rows.append(tr)
            for t, p in state.positions.items():
                holding_rows.append({"date": d, "ticker": t, "weight": p.weight, "sector": p.sector})
        if progress and (i % 250 == 0):
            log.info("%s nav=%.3f positions=%d rebalances=%d", d.date(), state.nav, len(state.positions), n_reb)

    timings["optimizer"] = t_opt
    timings["total"] = time.perf_counter() - t_all

    trades = pd.concat(trade_rows, ignore_index=True) if trade_rows else pd.DataFrame(columns=["date", "ticker", "action", "from_weight", "to_weight", "delta", "price", "pnl_since_entry", "reason", "trigger"])
    holdings = pd.DataFrame(holding_rows)
    equity = pd.DataFrame({"strategy": (1 + daily_ret).cumprod(), "benchmark": (1 + bench_ret).cumprod()})
    sells = trades[trades["action"] == "SELL"]["pnl_since_entry"].dropna() if len(trades) else pd.Series(dtype=float)
    rf = md.rf.reindex(dates).fillna(float(cfg.data.rf_fallback))
    mets = M.summarize(daily_ret, rf, bench_ret, turnover_total, sells)
    bmets = M.summarize(bench_ret, rf)
    yearly = M.yearly_table(daily_ret, bench_ret)
    params = {
        "preset": cfg.factors.preset,
        "weights_used": panel.weights_used,
        "max_names": int(cfg.optimizer.max_names),
        "min_names": int(cfg.optimizer.min_names),
        "interval_days": int(cfg.rebalance.interval_days),
        "min_weight_change": float(cfg.rebalance.min_weight_change),
        "cost_bps": float(cfg.rebalance.transaction_cost_bps),
    }
    return BacktestResult(
        start=dates[0],
        end=dates[-1],
        equity=equity,
        returns=daily_ret,
        benchmark_returns=bench_ret,
        trades=trades,
        holdings=holdings,
        metrics=mets,
        benchmark_metrics=bmets,
        yearly=yearly,
        n_rebalances=n_reb,
        n_exits=n_exit,
        n_harvests=n_harv,
        turnover_total=turnover_total,
        timings=timings,
        params=params,
    )
