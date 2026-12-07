"""GPU factor engine: builds the full (dates x tickers) factor panel in one pass."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from spm.accel import timer, to_device, to_host, xp
from spm.config import Config
from spm.data.loader import MarketData
from spm.factors import ops

log = logging.getLogger(__name__)


@dataclass
class FactorPanel:
    """Host-side DataFrames (dates x tickers). ``composite`` is the ranking score."""

    composite: pd.DataFrame
    factors: dict[str, pd.DataFrame]  # momentum, low_vol, quality, growth, revisions, sentiment
    vol_ann: pd.DataFrame  # 60d annualised vol (for the 50% filter and mu scaling)
    trend_strength: pd.DataFrame  # z of close / MA100 - 1
    earnings_momentum: pd.DataFrame  # z of eps revisions + surprise
    ma100: pd.DataFrame
    rel_strength: pd.DataFrame  # 20d return minus benchmark 20d return
    weights_used: dict[str, float]
    timings: dict[str, float] = field(default_factory=dict)

    def scores_at(self, date: pd.Timestamp) -> pd.Series:
        return self.composite.loc[date].dropna().sort_values(ascending=False)


def _frame(arr, index, columns) -> pd.DataFrame:
    return pd.DataFrame(to_host(arr), index=index, columns=columns)


def resolve_weights(cfg: Config, preset: str | None = None) -> dict[str, float]:
    preset = preset or cfg.factors.preset
    w = dict(cfg.factors.presets[preset])
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


class FactorEngine:
    def __init__(self, cfg: Config, preset: str | None = None):
        self.cfg = cfg
        self.weights = resolve_weights(cfg, preset)
        self.fcfg = cfg.factors

    def compute(self, md: MarketData, use_fundamentals: bool = True) -> FactorPanel:
        timings: dict[str, float] = {}
        idx, cols = md.adj_close.index, md.adj_close.columns
        with timer("to_device", timings):
            px = to_device(md.adj_close.values)
            close = to_device(md.close.values)
            eligible = to_device(md.eligible.values, dtype=bool)
            bench = to_device(md.benchmark.reindex(idx).values) if len(md.benchmark) else None
        ws = float(self.fcfg.winsor_sigma)
        rets = ops.pct_change(px)
        min_hist = int(self.fcfg.min_history_days)
        _, hist_n = ops.rolling_sum_count(rets, min_hist)
        base_mask = eligible & (hist_n >= min_hist * 0.9)

        factors: dict = {}
        with timer("momentum", timings):
            skip = int(self.fcfg.momentum.skip_days)
            zs = [
                ops.cross_sectional_zscore(ops.lagged_return(px, lb, skip), base_mask, ws)
                for lb in self.fcfg.momentum.lookbacks_days
            ]
            factors["momentum"] = ops.nanmean_stack(zs)

        with timer("volatility", timings):
            vols = {w: ops.rolling_vol_annualised(rets, int(w)) for w in self.fcfg.volatility.windows}
            zs = [ops.cross_sectional_zscore(v, base_mask, ws) for v in vols.values()]
            factors["low_vol"] = -ops.nanmean_stack(zs)
            vol60 = vols[min(vols)]

        with timer("trend", timings):
            ma100 = ops.rolling_mean(px, 100, min_periods=80)
            trend_raw = px / ma100 - 1.0
            trend_strength = ops.cross_sectional_zscore(trend_raw, base_mask, ws)
            r20 = ops.lagged_return(px, 20)
            if bench is not None:
                b20 = (bench / ops.shift(bench, 20) - 1.0)[:, None]
                rel_strength = r20 - b20
            else:
                rel_strength = r20

        fund = md.fundamentals if use_fundamentals else {}
        earnings_momentum = xp.full(px.shape, xp.nan)
        if fund:
            with timer("fundamentals", timings):

                def z(name, sign=1.0):
                    if name not in fund:
                        return None
                    arr = to_device(fund[name].reindex(index=idx, columns=cols).values)
                    return ops.cross_sectional_zscore(sign * arr, base_mask, ws)

                q = [a for a in (z("roe"), z("gross_margin"), z("fcf_growth")) if a is not None]
                if q:
                    factors["quality"] = ops.nanmean_stack(q)
                g_components = [z("revenue_growth"), z("eps_growth")]
                rev = [z("eps_rev_fy1_30d"), z("rev_updown_fy1")]
                rev = [a for a in rev if a is not None]
                if "revisions" in self.weights:
                    if rev:
                        factors["revisions"] = ops.nanmean_stack(rev)
                else:
                    g_components += rev
                g_components = [a for a in g_components if a is not None]
                if g_components:
                    factors["growth"] = ops.nanmean_stack(g_components)
                em = [a for a in rev + [z("last_eps_surprise")] if a is not None]
                if em:
                    earnings_momentum = ops.nanmean_stack(em)
                if "sentiment" in self.weights:
                    tone = z("news_sentiment")
                    if tone is not None:
                        factors["sentiment"] = tone

        with timer("composite", timings):
            composite = ops.weighted_composite(factors, self.weights)
            composite = xp.where(base_mask, composite, xp.nan)

        used = {k: v for k, v in self.weights.items() if k in factors}
        missing = [k for k in self.weights if k not in factors]
        if missing:
            log.info("factors unavailable (weights renormalised): %s", missing)

        with timer("to_host", timings):
            panel = FactorPanel(
                composite=_frame(composite, idx, cols),
                factors={k: _frame(v, idx, cols) for k, v in factors.items()},
                vol_ann=_frame(vol60, idx, cols),
                trend_strength=_frame(trend_strength, idx, cols),
                earnings_momentum=_frame(earnings_momentum, idx, cols),
                ma100=_frame(ma100, idx, cols),
                rel_strength=_frame(rel_strength, idx, cols),
                weights_used=used,
                timings=timings,
            )
        return panel


def rank_table(panel: FactorPanel, md: MarketData, date: pd.Timestamp, top: int = 50) -> pd.DataFrame:
    """Human-readable ranking at a date."""
    date = pd.Timestamp(date)
    if date not in panel.composite.index:
        date = panel.composite.index[panel.composite.index <= date][-1]
    rows = {"composite": panel.composite.loc[date]}
    for k, f in panel.factors.items():
        rows[k] = f.loc[date]
    rows["vol_ann"] = panel.vol_ann.loc[date]
    rows["trend"] = panel.trend_strength.loc[date]
    df = pd.DataFrame(rows).dropna(subset=["composite"]).sort_values("composite", ascending=False)
    df.insert(0, "sector", md.sectors.reindex(df.index))
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    df.attrs["date"] = date
    return df.head(top)
