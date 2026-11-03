"""Report writers: rebalance.md, trades.csv, portfolio.json, ranking.csv."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from spm.portfolio.rebalance import Decision
from spm.portfolio.state import PortfolioState


def _pct(x: float | None) -> str:
    return "" if x is None or pd.isna(x) else f"{x:+.1%}"


def _md_table(df: pd.DataFrame, floatfmt: dict[str, str] | None = None) -> str:
    if df is None or df.empty:
        return "_none_\n"
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in floatfmt and v is not None and not (isinstance(v, float) and pd.isna(v)):
                cells.append(format(v, floatfmt[c]))
            elif isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:.4g}")
            else:
                cells.append("" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_rebalance_report(out_dir: Path, dec: Decision, state: PortfolioState, ranking: pd.DataFrame | None, cfg_summary: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = pd.Timestamp(dec.date).date()

    # trades.csv
    trades = dec.trades if dec.trades is not None else pd.DataFrame(columns=["ticker", "action", "from_weight", "to_weight", "delta", "price", "pnl_since_entry", "reason"])
    trades.to_csv(out_dir / "trades.csv", index=False)

    # portfolio.json
    state.save(out_dir / "portfolio.json")

    if ranking is not None:
        ranking.to_csv(out_dir / "ranking.csv")

    # rebalance.md
    md = [f"# Rebalance report: {date}", ""]
    md.append(f"**Trigger:** `{dec.trigger}`  ")
    md.append(f"**Last scheduled rebalance:** {state.last_rebalance}  ")
    md.append(f"**Factor preset:** {cfg_summary.get('preset')} (weights used: {cfg_summary.get('weights_used')})  ")
    if dec.notes:
        md.append("**Notes:** " + "; ".join(dec.notes) + "  ")
    md.append("")

    if dec.trigger == "none":
        md.append("No scheduled rebalance due and no emergency exits triggered. No trades.")
        md.append("")
    else:
        if dec.exits:
            md.append("## Emergency exits")
            md.append(_md_table(pd.DataFrame([{"ticker": e.ticker, "reason": e.reason, "detail": e.detail} for e in dec.exits])))
        if dec.harvests:
            md.append("## Tax-loss harvests")
            md.append(_md_table(pd.DataFrame([{"sell": h.sell, "pnl": _pct(h.pnl), "sector": h.sector, "replacement": h.replacement or "(optimizer chooses)"} for h in dec.harvests])))
        if dec.locked:
            md.append(f"**Locked (held < min hold):** {', '.join(dec.locked)}  ")
        if dec.blocked:
            md.append(f"**Blocked (exits / wash-sale):** {', '.join(dec.blocked)}  ")
        md.append("")
        if dec.opt is not None:
            o = dec.opt
            md.append("## Optimizer")
            md.append(f"- Method: `{o.method}` over **{o.n_subsets:,}** enumerated subsets in {o.timings.get('gpu_batch', 0):.2f}s (GPU), re-solve {o.timings.get('resolve', 0):.2f}s")
            md.append(f"- Ex-ante Sharpe {o.sharpe:.2f}, expected return {o.exp_return:.1%}, volatility {o.vol:.1%}")
            md.append(f"- Sector exposure: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(o.sector_exposure.items(), key=lambda kv: -kv[1])))
            md.append("")
            if o.top_alternatives is not None and len(o.top_alternatives):
                md.append("<details><summary>Top alternative subsets</summary>\n")
                md.append(_md_table(o.top_alternatives.head(5), {"objective": ".3f", "sharpe": ".3f"}))
                md.append("</details>\n")
        md.append("## Trades")
        t = trades.copy()
        for c in ("from_weight", "to_weight", "delta", "pnl_since_entry"):
            if c in t:
                t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}" if c in ("delta", "pnl_since_entry") else f"{v:.1%}")
        if "price" in t:
            t["price"] = t["price"].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}")
        active = t[t["action"] != "HOLD"]
        md.append(_md_table(active))
        md.append(f"One-way turnover: **{dec.turnover:.1%}**  ")
        md.append("")

    md.append("## Target portfolio")
    pos = pd.DataFrame(
        [
            {
                "ticker": t,
                "weight": f"{p.weight:.1%}",
                "sector": p.sector,
                "entry_date": p.entry_date,
                "entry_price": f"{p.entry_price:,.2f}",
                "held_days": p.holding_days(dec.date),
            }
            for t, p in sorted(state.positions.items(), key=lambda kv: -kv[1].weight)
        ]
    )
    md.append(_md_table(pos))
    md.append("")
    if ranking is not None and len(ranking):
        md.append("## Top of the factor ranking")
        r = ranking.head(20).reset_index().rename(columns={"index": "ticker"})
        num = [c for c in r.columns if r[c].dtype.kind == "f"]
        md.append(_md_table(r, {c: ".2f" for c in num}))
        md.append("")
    md.append("---")
    md.append("Signals only: execute manually. Prices are adjusted closes at decision time.")
    path = out_dir / "rebalance.md"
    path.write_text("\n".join(md))
    return path


def write_exit_report(out_dir: Path, dec: Decision, state: PortfolioState) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date = pd.Timestamp(dec.date).date()
    md = [f"# Daily exit check: {date}", ""]
    if not dec.exits:
        md.append("No emergency exit conditions triggered.")
    else:
        md.append(_md_table(pd.DataFrame([{"ticker": e.ticker, "reason": e.reason, "detail": e.detail} for e in dec.exits])))
    md.append("")
    md.append("## Holdings")
    rows = []
    for t, p in state.positions.items():
        rows.append({"ticker": t, "weight": f"{p.weight:.1%}", "entry": p.entry_date, "held_days": p.holding_days(dec.date), "pnl": _pct(p.pnl(p.last_price) if p.last_price else None)})
    md.append(_md_table(pd.DataFrame(rows)))
    path = out_dir / "exits.md"
    path.write_text("\n".join(md))
    (out_dir / "exits.json").write_text(json.dumps([e.__dict__ for e in dec.exits], indent=2, default=str))
    return path


def write_backtest_report(out_dir: Path, result, cfg_summary: dict) -> Path:
    """``result`` is a spm.backtest.engine.BacktestResult."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity.to_csv(out_dir / "equity.csv")
    result.trades.to_csv(out_dir / "trades.csv", index=False)
    result.holdings.to_csv(out_dir / "holdings.csv", index=False)
    pd.Series(result.metrics).to_json(out_dir / "metrics.json", indent=2)
    md = [f"# Backtest {result.start.date()} to {result.end.date()}", ""]
    md.append(f"Preset `{cfg_summary.get('preset')}`, {cfg_summary.get('max_names')} names max, rebalance every {cfg_summary.get('interval_days')} days, costs {cfg_summary.get('cost_bps')} bps/side.")
    md.append("")
    md.append("## Metrics")
    rows = []
    for k, v in result.metrics.items():
        if isinstance(v, dict):
            continue
        rows.append({"metric": k, "strategy": v, "benchmark": result.benchmark_metrics.get(k, "")})
    md.append(_md_table(pd.DataFrame(rows)))
    md.append("")
    md.append("## Yearly returns")
    md.append(_md_table(result.yearly.reset_index()))
    md.append("")
    md.append(f"Rebalances: {result.n_rebalances}, emergency exits: {result.n_exits}, harvests: {result.n_harvests}, GPU optimizer time {result.timings.get('optimizer', 0):.1f}s of {result.timings.get('total', 0):.1f}s total.")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        result.equity[["strategy", "benchmark"]].plot(ax=ax[0], logy=True)
        ax[0].set_title("Growth of $1 (log)")
        dd = result.equity["strategy"] / result.equity["strategy"].cummax() - 1
        dd.plot(ax=ax[1], color="firebrick")
        ax[1].set_title("Drawdown")
        fig.tight_layout()
        fig.savefig(out_dir / "equity.png", dpi=120)
        plt.close(fig)
        md.append("")
        md.append("![equity](equity.png)")
    except Exception:  # noqa: BLE001
        pass
    path = out_dir / "backtest.md"
    path.write_text("\n".join(md))
    return path
