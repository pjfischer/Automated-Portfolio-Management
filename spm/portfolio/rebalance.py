"""Rebalance decision engine, shared by the live CLI and the backtest.

Each trading day ``step`` is called with the current ``PortfolioState`` and a
``DayContext``. It:

1. evaluates emergency exits (always allowed),
2. decides whether a scheduled rebalance is due (every ``interval_days``),
3. if either fires: builds the candidate list, locks positions held for fewer
   than ``min_hold_days``, applies tax-loss harvesting, runs the GPU optimizer
   with the locked names forced in, suppresses trades below the
   ``min_weight_change`` threshold, and updates the state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spm.config import Config
from spm.optimize.max_sharpe_gpu import OptResult, optimize_max_sharpe
from spm.portfolio.context import DayContext
from spm.portfolio.exits import ExitSignal, check_exits
from spm.portfolio.state import PortfolioState
from spm.portfolio.tax import Harvest, apply_trade_threshold, harvest_losses
from spm.risk.covariance import annualised_cov
from spm.risk.expected_returns import expected_returns
from spm.risk.filters import select_candidates

log = logging.getLogger(__name__)


@dataclass
class Decision:
    date: pd.Timestamp
    trigger: str  # none | scheduled | exit | initial
    exits: list[ExitSignal] = field(default_factory=list)
    harvests: list[Harvest] = field(default_factory=list)
    locked: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    candidates: pd.DataFrame | None = None
    opt: OptResult | None = None
    target_weights: pd.Series | None = None
    trades: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def traded(self) -> bool:
        return self.trades is not None and bool((self.trades["action"] != "HOLD").any())

    @property
    def turnover(self) -> float:
        if self.trades is None:
            return 0.0
        return float(0.5 * self.trades["delta"].abs().sum())


def is_rebalance_due(state: PortfolioState, date, interval_days: int) -> bool:
    if state.is_empty() or state.last_rebalance is None:
        return True
    return state.days_since_rebalance(date) >= interval_days


def _held_vol_ok(t: str, ctx: DayContext, cfg: Config) -> bool:
    v = ctx.vol_ann.get(t)
    return pd.notna(v) and v <= float(cfg.risk.max_annual_vol) * 1.25  # some slack for held names


def step(state: PortfolioState, ctx: DayContext, cfg: Config, force: bool = False, backend: str = "auto") -> Decision:
    date = ctx.date
    rb = cfg.rebalance
    dec = Decision(date=date, trigger="none")

    dec.exits = check_exits(state, ctx, cfg)
    scheduled = is_rebalance_due(state, date, int(rb.interval_days))
    if not (scheduled or dec.exits or force):
        return dec
    dec.trigger = "initial" if state.is_empty() else ("scheduled" if (scheduled or force) else "exit")

    exit_names = {e.ticker for e in dec.exits}
    state.purge_wash_sale(date, int(cfg.tax.wash_sale_days))
    blocked = state.wash_sale_blocked(date, int(cfg.tax.wash_sale_days)) | exit_names
    remaining = [t for t in state.positions if t not in exit_names]

    if dec.trigger == "exit":
        # emergency exit only: keep everything else, let the optimizer pick replacements
        must_hold = list(remaining)
    else:
        must_hold = [t for t in state.locked(date, int(rb.min_hold_days)) if t not in exit_names]
    dec.locked = list(must_hold)

    n_cand = int(cfg.optimizer.n_candidates)
    # wide ranking (2N) used for the hysteresis band of current holdings
    wide = select_candidates(ctx.scores, ctx.vol_ann, ctx.eligible, ctx.sectors, cfg, n_candidates=2 * n_cand, blocklist=blocked)
    # current holdings still inside the top-2N (and passing hard filters) stay in
    # the optimizer's universe so the turnover penalty can decide whether they are
    # worth keeping; holdings that fell further are "deteriorating" and are dropped
    keep_held = [t for t in remaining if t in wide.index and t not in blocked]

    # tax-loss harvesting (scheduled rebalances only)
    if dec.trigger in ("scheduled",):
        dec.harvests = harvest_losses(state, ctx, wide, cfg, protected=set(must_hold) | exit_names)
        for h in dec.harvests:
            blocked.add(h.sell)
            if h.replacement:
                must_hold.append(h.replacement)
    wide = wide[~wide.index.isin(blocked)]
    keep_held = [t for t in keep_held if t not in blocked]

    # assemble the optimizer universe: forced names, held names in the band, then
    # the best new candidates, capped at n_candidates (enumeration cost ~ C(N, k))
    order = list(dict.fromkeys(must_hold + keep_held + list(wide.index)))
    chosen = order[: max(n_cand, len(must_hold))]
    extra = [t for t in chosen if t not in wide.index]
    cands = wide.reindex([t for t in chosen if t in wide.index])
    if extra:
        rows = pd.DataFrame(
            {
                "score": ctx.scores.reindex(extra).fillna(ctx.scores.min() if ctx.scores.notna().any() else 0.0),
                "vol_ann": ctx.vol_ann.reindex(extra).fillna(ctx.vol_ann.median()),
                "sector": ctx.sectors.reindex(extra).fillna("Unknown"),
                "eligible": True,
            }
        )
        cands = pd.concat([cands, rows])
    cands = cands.loc[[t for t in chosen if t in cands.index]]
    dec.candidates = cands
    dec.blocked = sorted(blocked)

    if len(must_hold) > int(cfg.optimizer.max_names):
        dec.notes.append("more locked names than max_names; holding")
        targets = state.weights.drop(labels=list(exit_names), errors="ignore")
        targets = targets / targets.sum()
    elif len(cands) < max(int(cfg.optimizer.min_names), int(np.ceil(1.0 / float(cfg.optimizer.max_weight)))):
        dec.notes.append("too few candidates after filters; holding")
        targets = state.weights.drop(labels=list(exit_names), errors="ignore")
        if targets.sum() > 0:
            targets = targets / targets.sum()
    else:
        names = list(cands.index)
        rets = ctx.returns_window.reindex(columns=names)
        C, _ = annualised_cov(rets.values, cfg.risk.cov_method, float(cfg.risk.ewma_halflife))
        cov = pd.DataFrame(C, index=names, columns=names)
        mu = expected_returns(
            cands["score"],
            cands["vol_ann"],
            ctx.earnings_momentum,
            ctx.trend_strength,
            ctx.rf,
            float(cfg.risk.expected_return.top_target),
            float(cfg.risk.expected_return.earnings_momentum_weight),
            float(cfg.risk.expected_return.trend_strength_weight),
        )
        cur_w = state.weights if not state.is_empty() else None
        try:
            opt = optimize_max_sharpe(
                mu, cov, ctx.rf, ctx.sectors, cfg,
                current_weights=cur_w, must_hold=must_hold,
                scenarios=rets if str(cfg.optimizer.get("objective", "max_sharpe")) == "mean_cvar" else None,
                backend=backend,
            )
            dec.opt = opt
            targets = opt.weights
        except ValueError as exc:
            dec.notes.append(f"optimizer failed: {exc}; holding")
            targets = state.weights.drop(labels=list(exit_names), errors="ignore")
            if targets.sum() > 0:
                targets = targets / targets.sum()

    if not state.is_empty() and len(targets):
        cur = state.weights.drop(labels=list(exit_names), errors="ignore")
        targets = apply_trade_threshold(cur, targets, float(rb.min_weight_change))
    dec.target_weights = targets

    reasons: dict[str, str] = {e.ticker: f"exit:{e.reason}" for e in dec.exits}
    for h in dec.harvests:
        reasons[h.sell] = f"tax_loss_harvest ({h.pnl:+.1%})"
        if h.replacement:
            reasons[h.replacement] = f"replacement for {h.sell}"
    for t in must_hold:
        reasons.setdefault(t, "locked (min hold)" if t in state.positions else reasons.get(t, ""))
    dec.trades = state.apply_targets(targets, date, ctx.adj_close, ctx.sectors, reasons)
    if dec.trigger in ("scheduled", "initial"):
        state.last_rebalance = str(date.date())
    return dec
