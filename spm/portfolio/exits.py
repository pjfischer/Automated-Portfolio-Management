"""Emergency exit rules, evaluated daily regardless of the 14-day holding period."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from spm.config import Config
from spm.portfolio.context import DayContext
from spm.portfolio.state import PortfolioState


@dataclass
class ExitSignal:
    ticker: str
    reason: str  # trend_break | stop_loss | earnings_miss
    detail: str


def check_exits(state: PortfolioState, ctx: DayContext, cfg: Config) -> list[ExitSignal]:
    ex = cfg.exits
    stop = float(ex.stop_loss)
    rev_thr = float(ex.revenue_miss_threshold)
    out: list[ExitSignal] = []
    for t, pos in state.positions.items():
        px = ctx.adj_close.get(t)
        if px is None or pd.isna(px):
            continue
        pnl = pos.pnl(float(px))
        if pnl <= stop:
            out.append(ExitSignal(t, "stop_loss", f"{pnl:+.1%} since entry (limit {stop:+.0%})"))
            continue
        close = ctx.close.get(t)
        ma = ctx.ma100.get(t)
        rs = ctx.rel_strength.get(t)
        if pd.notna(close) and pd.notna(ma) and pd.notna(rs) and close < ma and rs < 0:
            out.append(ExitSignal(t, "trend_break", f"close {close:.2f} < MA{ex.trend_ma_days} {ma:.2f}, 20d rel strength {rs:+.1%}"))
            continue
        rsur = ctx.revenue_surprise.get(t) if len(ctx.revenue_surprise) else None
        if rsur is not None and pd.notna(rsur) and rsur <= rev_thr:
            out.append(ExitSignal(t, "earnings_miss", f"revenue surprise {rsur:+.1%} (limit {rev_thr:+.0%})"))
            continue
        esur = ctx.eps_surprise.get(t) if len(ctx.eps_surprise) else None
        if esur is not None and pd.notna(esur) and esur <= rev_thr:
            out.append(ExitSignal(t, "earnings_miss", f"EPS surprise {esur:+.1%} (revenue surprise unavailable; EPS proxy)"))
    return out
