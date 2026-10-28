"""Portfolio state: holdings with entry dates/prices, wash-sale blocklist, event log.

Weights are tracked as fractions of NAV. Between rebalances they drift with
returns (``mark_to_market``). The same object is used by the live CLI (persisted
as JSON) and by the backtest (in memory).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


def _ts(x) -> pd.Timestamp | None:
    return None if x is None else pd.Timestamp(x)


@dataclass
class Position:
    ticker: str
    weight: float
    entry_date: str  # ISO date
    entry_price: float  # adjusted close at entry
    sector: str = "Unknown"
    target_weight: float | None = None
    last_price: float | None = None

    def holding_days(self, date: pd.Timestamp) -> int:
        return int((pd.Timestamp(date) - pd.Timestamp(self.entry_date)).days)

    def pnl(self, price: float) -> float:
        return price / self.entry_price - 1.0 if self.entry_price else 0.0


@dataclass
class PortfolioState:
    as_of: str | None = None
    nav: float = 1.0
    positions: dict[str, Position] = field(default_factory=dict)
    last_rebalance: str | None = None
    wash_sale: dict[str, str] = field(default_factory=dict)  # ticker -> date sold at a loss
    events: list[dict] = field(default_factory=list)

    # --- persistence ----------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["positions"] = {k: asdict(v) for k, v in self.positions.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioState":
        st = cls(
            as_of=d.get("as_of"),
            nav=float(d.get("nav", 1.0)),
            last_rebalance=d.get("last_rebalance"),
            wash_sale=dict(d.get("wash_sale", {})),
            events=list(d.get("events", [])),
        )
        st.positions = {k: Position(**v) for k, v in d.get("positions", {}).items()}
        return st

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> "PortfolioState":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text()))

    # --- views ----------------------------------------------------------
    @property
    def weights(self) -> pd.Series:
        return pd.Series({k: v.weight for k, v in self.positions.items()}, dtype=float)

    @property
    def tickers(self) -> list[str]:
        return list(self.positions)

    def is_empty(self) -> bool:
        return not self.positions

    def days_since_rebalance(self, date) -> int | None:
        if self.last_rebalance is None:
            return None
        return int((pd.Timestamp(date) - pd.Timestamp(self.last_rebalance)).days)

    def locked(self, date, min_hold_days: int) -> list[str]:
        """Positions that cannot be sold yet (held < min_hold_days)."""
        return [t for t, p in self.positions.items() if p.holding_days(date) < min_hold_days]

    def wash_sale_blocked(self, date, window_days: int) -> set[str]:
        d = pd.Timestamp(date)
        return {t for t, sold in self.wash_sale.items() if (d - pd.Timestamp(sold)).days < window_days}

    def purge_wash_sale(self, date, window_days: int) -> None:
        d = pd.Timestamp(date)
        self.wash_sale = {t: s for t, s in self.wash_sale.items() if (d - pd.Timestamp(s)).days < window_days}

    # --- mutation -------------------------------------------------------
    def mark_to_market(self, returns: pd.Series, date, cost: float = 0.0) -> float:
        """Apply one period of asset returns; returns portfolio return net of ``cost``."""
        if not self.positions:
            self.as_of = str(pd.Timestamp(date).date())
            return 0.0
        w = self.weights
        r = returns.reindex(w.index).fillna(0.0)
        port_ret = float((w * r).sum()) - cost
        new_w = w * (1.0 + r)
        total = new_w.sum()
        if total > 0:
            new_w = new_w / total * (w.sum())  # keep invested fraction
        for t, p in self.positions.items():
            p.weight = float(new_w[t])
        self.nav *= 1.0 + port_ret
        self.as_of = str(pd.Timestamp(date).date())
        return port_ret

    def apply_targets(self, targets: pd.Series, date, prices: pd.Series, sectors: pd.Series, reasons: dict[str, str] | None = None) -> pd.DataFrame:
        """Move to target weights. Returns the trade list."""
        date = pd.Timestamp(date)
        reasons = reasons or {}
        cur = self.weights
        all_names = sorted(set(cur.index) | set(targets.index))
        rows = []
        for t in all_names:
            w0 = float(cur.get(t, 0.0))
            w1 = float(targets.get(t, 0.0))
            if not np.isfinite(w1) or w1 < 1e-9:
                w1 = 0.0
            if t not in self.positions and w1 == 0.0:
                continue  # never held and nothing to buy: no trade row
            delta = w1 - w0
            if abs(delta) < 1e-9:
                action = "HOLD"
            elif w0 == 0:
                action = "BUY"
            elif w1 == 0:
                action = "SELL"
            else:
                action = "ADD" if delta > 0 else "TRIM"
            px = float(prices.get(t, float("nan")))
            pnl = self.positions[t].pnl(px) if t in self.positions and pd.notna(px) else None
            rows.append(
                {
                    "ticker": t,
                    "action": action,
                    "from_weight": w0,
                    "to_weight": w1,
                    "delta": delta,
                    "price": px,
                    "pnl_since_entry": pnl,
                    "reason": reasons.get(t, ""),
                }
            )
            if action == "SELL":
                if pnl is not None and pnl < 0:
                    self.wash_sale[t] = str(date.date())
                self.events.append({"date": str(date.date()), "ticker": t, "event": "sell", "pnl": pnl, "reason": reasons.get(t, "")})
                del self.positions[t]
            elif action == "BUY":
                self.positions[t] = Position(
                    ticker=t,
                    weight=w1,
                    entry_date=str(date.date()),
                    entry_price=px,
                    sector=str(sectors.get(t, "Unknown")),
                    target_weight=w1,
                    last_price=px,
                )
                self.events.append({"date": str(date.date()), "ticker": t, "event": "buy", "reason": reasons.get(t, "")})
            else:
                p = self.positions[t]
                p.weight = w1
                p.target_weight = w1
                p.last_price = px
        self.as_of = str(date.date())
        return pd.DataFrame(rows)
