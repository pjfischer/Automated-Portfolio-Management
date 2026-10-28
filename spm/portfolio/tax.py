"""Tax-aware rules: trade threshold and tax-loss harvesting with a wash-sale guard."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from spm.config import Config
from spm.portfolio.context import DayContext
from spm.portfolio.state import PortfolioState


@dataclass
class Harvest:
    sell: str
    replacement: str | None
    pnl: float
    sector: str


def apply_trade_threshold(current: pd.Series, target: pd.Series, min_change: float) -> pd.Series:
    """Suppress trades whose |weight change| <= min_change.

    Names present in both books with a small change keep their current weight;
    the remaining budget is distributed over the names that do trade, in
    proportion to their target weights.
    """
    cur = current.reindex(sorted(set(current.index) | set(target.index))).fillna(0.0)
    tgt = target.reindex(cur.index).fillna(0.0)
    both = (cur > 0) & (tgt > 0)
    small = both & ((tgt - cur).abs() <= min_change + 1e-12)
    out = tgt.copy()
    out[small] = cur[small]
    fixed = out[small].sum()
    moving = ~small & (tgt > 0)
    budget = 1.0 - fixed
    tot = tgt[moving].sum()
    if tot > 0 and budget > 1e-6:
        out[moving] = tgt[moving] / tot * budget
    elif moving.any():
        # drifted holdings already consume the whole budget: nothing meaningful can
        # be bought, so keep the current book instead of opening dust positions
        out = cur[cur > 0].copy()
    out = out[out > 1e-6]
    return out / out.sum()


def harvest_losses(
    state: PortfolioState,
    ctx: DayContext,
    candidates: pd.DataFrame,
    cfg: Config,
    protected: set[str] | None = None,
) -> list[Harvest]:
    """Positions with unrealised loss below the threshold are sold and replaced by
    the best-ranked *different* company in the same sector that is not already
    held and not blocked by a recent loss sale."""
    if not cfg.tax.enabled:
        return []
    thr = float(cfg.tax.harvest_loss_threshold)
    min_hold = int(cfg.rebalance.min_hold_days)
    blocked = state.wash_sale_blocked(ctx.date, int(cfg.tax.wash_sale_days))
    protected = protected or set()
    held = set(state.positions)
    out: list[Harvest] = []
    taken: set[str] = set()
    for t, pos in state.positions.items():
        if t in protected or pos.holding_days(ctx.date) < min_hold:
            continue
        px = ctx.adj_close.get(t)
        if px is None or pd.isna(px):
            continue
        pnl = pos.pnl(float(px))
        if pnl > thr:
            continue
        sector = pos.sector
        same = candidates[(candidates["sector"] == sector) & ~candidates.index.isin(held | blocked | taken)]
        repl = str(same.index[0]) if len(same) else None
        if repl:
            taken.add(repl)
        out.append(Harvest(sell=t, replacement=repl, pnl=pnl, sector=sector))
    return out
