"""Rules engine scenarios: min-hold lock, stop-loss, trend break, 3% threshold, wash-sale block."""

import numpy as np
import pandas as pd

from spm.config import load_config
from spm.portfolio.context import DayContext
from spm.portfolio.exits import check_exits
from spm.portfolio.rebalance import is_rebalance_due, step
from spm.portfolio.state import PortfolioState, Position
from spm.portfolio.tax import apply_trade_threshold


def _ctx(date, names, scores=None, px=None, close=None, ma=None, rs=None, vol=None, rets=None):
    n = len(names)
    scores = pd.Series(scores if scores is not None else np.linspace(2, -1, n), index=names)
    px = pd.Series(px if px is not None else 100.0, index=names)
    close = pd.Series(close if close is not None else px.values, index=names)
    ma = pd.Series(ma if ma is not None else 90.0, index=names)
    rs = pd.Series(rs if rs is not None else 0.01, index=names)
    vol = pd.Series(vol if vol is not None else 0.25, index=names)
    if rets is None:
        rng = np.random.default_rng(0)
        rets = pd.DataFrame(rng.normal(0, 0.012, (252, n)), columns=names)
    sectors = pd.Series([["Information Technology", "Health Care", "Energy", "Financials", "Industrials"][i % 5] for i in range(n)], index=names)
    return DayContext(
        date=pd.Timestamp(date),
        scores=scores,
        vol_ann=vol,
        eligible=pd.Series(True, index=names),
        sectors=sectors,
        close=close,
        adj_close=px,
        returns_window=rets,
        ma100=ma,
        rel_strength=rs,
        earnings_momentum=pd.Series(0.0, index=names),
        trend_strength=pd.Series(0.0, index=names),
        rf=0.02,
    )


NAMES = [f"N{i:02d}" for i in range(25)]


def _state_with(names, date="2024-01-02", px=100.0, weights=None):
    st = PortfolioState()
    w = weights or {t: 1 / len(names) for t in names}
    for t in names:
        st.positions[t] = Position(ticker=t, weight=w[t], entry_date=date, entry_price=px, sector="Information Technology")
    st.last_rebalance = date
    st.as_of = date
    return st


def test_stop_loss_and_trend_break_detection():
    cfg = load_config()
    st = _state_with(["N00", "N01", "N02"])
    px = pd.Series({"N00": 80.0, "N01": 100.0, "N02": 100.0}).reindex(NAMES).fillna(100.0)
    close = px.copy()
    close["N01"] = 85.0  # below MA100 (90) ...
    rs = pd.Series(0.01, index=NAMES)
    rs["N01"] = -0.05  # ... and negative relative strength
    ctx = _ctx("2024-01-10", NAMES, px=px.values, close=close.values, rs=rs.values)
    exits = {e.ticker: e.reason for e in check_exits(st, ctx, cfg)}
    assert exits == {"N00": "stop_loss", "N01": "trend_break"}


def test_min_hold_blocks_sale_of_young_positions():
    cfg = load_config(overrides={"rebalance": {"interval_days": 1, "min_hold_days": 14}})
    held = NAMES[15:22]  # low-score names bought 5 days ago
    st = _state_with(held, date="2024-01-05")
    ctx = _ctx("2024-01-10", NAMES)
    dec = step(st, ctx, cfg, force=True)
    assert set(held) <= set(st.positions), "young positions must not be sold"
    assert set(dec.locked) == set(held)


def test_positions_can_be_sold_after_min_hold():
    cfg = load_config(overrides={"rebalance": {"interval_days": 14, "min_hold_days": 14}})
    held = NAMES[15:22]
    st = _state_with(held, date="2024-01-02")
    ctx = _ctx("2024-01-30", NAMES)
    assert is_rebalance_due(st, ctx.date, 14)
    dec = step(st, ctx, cfg)
    assert dec.trigger == "scheduled"
    assert dec.locked == []
    # the optimizer should rotate into higher-score names
    assert any(t in st.positions for t in NAMES[:7])


def test_emergency_exit_between_rebalances_keeps_others():
    cfg = load_config(overrides={"rebalance": {"interval_days": 14, "min_hold_days": 14}})
    held = NAMES[:8]
    st = _state_with(held, date="2024-01-02")
    px = pd.Series(100.0, index=NAMES)
    px["N03"] = 70.0
    ctx = _ctx("2024-01-08", NAMES, px=px.values)
    dec = step(st, ctx, cfg)
    assert dec.trigger == "exit"
    assert "N03" not in st.positions
    assert set(held) - {"N03"} <= set(st.positions)
    assert st.last_rebalance == "2024-01-02"  # not a scheduled rebalance


def test_trade_threshold_suppresses_small_changes():
    cur = pd.Series({"A": 0.10, "B": 0.10, "C": 0.20, "D": 0.60})
    tgt = pd.Series({"A": 0.12, "B": 0.10, "C": 0.08, "D": 0.70})
    out = apply_trade_threshold(cur, tgt, 0.03)
    # A and B move by <= 3%: untouched. C and D trade and share the remaining budget 80/20 -> 8/78 ratio
    assert np.isclose(out["A"], 0.10) and np.isclose(out["B"], 0.10)
    assert np.isclose(out.sum(), 1.0)
    assert out["C"] < 0.20 and out["D"] > 0.60
    assert np.isclose(out["C"] / out["D"], 0.08 / 0.70)


def test_trade_threshold_no_dust_when_budget_exhausted():
    # all held names move by <= 3% and already sum to ~1 -> a new name cannot be bought
    cur = pd.Series({"A": 0.34, "B": 0.33, "C": 0.33})
    tgt = pd.Series({"A": 0.33, "B": 0.33, "C": 0.33, "D": 0.01})
    out = apply_trade_threshold(cur, tgt, 0.03)
    assert "D" not in out.index
    assert np.isclose(out.sum(), 1.0)


def test_apply_targets_ignores_zero_weight_new_names():
    st = _state_with(["N00"])
    targets = pd.Series({"N00": 1.0, "HSY": 0.0, "XYZ": 1e-12})
    px = pd.Series(100.0, index=["N00", "HSY", "XYZ"])
    trades = st.apply_targets(targets, "2024-01-10", px, pd.Series("Energy", index=px.index))
    assert set(trades["ticker"]) == {"N00"}
    assert set(st.positions) == {"N00"}


def test_wash_sale_blocks_repurchase():
    cfg = load_config(overrides={"rebalance": {"interval_days": 1, "min_hold_days": 0}})
    st = _state_with(["N00"], date="2023-12-01")
    st.wash_sale = {"N01": "2024-01-01"}  # sold at a loss 9 days ago
    ctx = _ctx("2024-01-10", NAMES)
    dec = step(st, ctx, cfg, force=True)
    assert "N01" not in st.positions
    assert "N01" in dec.blocked
    # after the wash-sale window the name is purchasable again
    st2 = _state_with(["N00"], date="2023-12-01")
    st2.wash_sale = {"N01": "2023-11-01"}
    ctx2 = _ctx("2024-01-10", NAMES)
    dec2 = step(st2, ctx2, cfg, force=True)
    assert "N01" not in dec2.blocked


def test_state_roundtrip(tmp_path):
    st = _state_with(["N00", "N01"])
    st.wash_sale = {"X": "2024-01-01"}
    st.save(tmp_path / "s.json")
    st2 = PortfolioState.load(tmp_path / "s.json")
    assert st2.weights.equals(st.weights)
    assert st2.wash_sale == st.wash_sale
    assert st2.positions["N00"].entry_date == "2024-01-02"
