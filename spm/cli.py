"""spm command line: update-data | rank | rebalance | check-exits | backtest | sweep."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from spm.config import Config, load_config

warnings.filterwarnings("ignore")
app = typer.Typer(add_completion=False, help="GPU factor portfolio manager (DGX Spark)")
console = Console()


def _setup(config: str | None, verbose: bool) -> Config:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    return load_config(config)


def _print_df(df: pd.DataFrame, title: str, max_rows: int = 30) -> None:
    tb = Table(title=title, show_lines=False)
    cols = [str(c) for c in df.columns]
    tb.add_column(df.index.name or "")
    for c in cols:
        tb.add_column(c, justify="right")
    for idx, row in df.head(max_rows).iterrows():
        tb.add_row(str(idx), *[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.values])
    console.print(tb)


def _overrides(preset, max_names, interval, min_change, objective) -> dict:
    ov: dict = {}
    if preset:
        ov.setdefault("factors", {})["preset"] = preset
    if max_names:
        ov.setdefault("optimizer", {})["max_names"] = max_names
    if objective:
        ov.setdefault("optimizer", {})["objective"] = objective
    if interval:
        ov.setdefault("rebalance", {})["interval_days"] = interval
    if min_change is not None:
        ov.setdefault("rebalance", {})["min_weight_change"] = min_change
    return ov


@app.command("update-data")
def update_data(
    config: str = typer.Option(None, help="config yaml"),
    refresh_universe: bool = typer.Option(False, help="re-scrape index constituents"),
    no_fundamentals: bool = typer.Option(False, help="prices only"),
    full_refresh: bool = typer.Option(False, help="re-download full price history"),
    verbose: bool = typer.Option(True),
):
    """Download/refresh prices, risk-free rate, fundamentals snapshot, statements and news sentiment."""
    cfg = _setup(config, verbose)
    from spm.data.loader import update_all

    summary = update_all(cfg, refresh_universe=refresh_universe, fundamentals=not no_fundamentals, full_refresh=full_refresh)
    console.print(summary)


@app.command()
def rank(
    config: str = typer.Option(None),
    date: str = typer.Option(None, help="as-of date (default: last available)"),
    top: int = typer.Option(30),
    preset: str = typer.Option(None, help="basic | advanced"),
    verbose: bool = typer.Option(False),
):
    """Print the factor ranking as of a date."""
    cfg = _setup(config, verbose)
    if preset:
        cfg = load_config(config, {"factors": {"preset": preset}})
    from spm.accel import device_name
    from spm.data.loader import load_market_data
    from spm.factors.engine import FactorEngine, rank_table

    md = load_market_data(cfg)
    panel = FactorEngine(cfg).compute(md)
    d = pd.Timestamp(date) if date else md.dates[-1]
    tbl = rank_table(panel, md, d, top=top)
    console.print(f"[bold]Factor ranking as of {tbl.attrs['date'].date()}[/bold]  (device: {device_name()}, factor pass {sum(panel.timings.values()):.2f}s, weights {panel.weights_used})")
    _print_df(tbl.round(3), "composite ranking", max_rows=top)


@app.command()
def rebalance(
    config: str = typer.Option(None),
    date: str = typer.Option(None, help="decision date (default: last available close)"),
    force: bool = typer.Option(False, help="rebalance even if not due"),
    dry_run: bool = typer.Option(False, help="do not persist state"),
    preset: str = typer.Option(None),
    objective: str = typer.Option(None, help="max_sharpe | mean_cvar"),
    out: str = typer.Option(None, help="report directory (default reports/<date>)"),
    verbose: bool = typer.Option(False),
):
    """Run the scheduled rebalance check, write the report, and email the trade list and target portfolio."""
    cfg = _setup(config, verbose)
    ov = _overrides(preset, None, None, None, objective)
    if ov:
        cfg = load_config(config, ov)
    from spm.data.loader import load_market_data
    from spm.factors.engine import FactorEngine, rank_table
    from spm.portfolio.context import build_context
    from spm.portfolio.rebalance import step
    from spm.portfolio.state import PortfolioState
    from spm.reports.report import write_rebalance_report

    md = load_market_data(cfg)
    panel = FactorEngine(cfg).compute(md)
    d = pd.Timestamp(date) if date else md.dates[-1]
    if d not in md.dates:
        d = md.dates[md.dates <= d][-1]
    state_path = cfg.resolve(cfg.paths.state_file)
    state = PortfolioState.load(state_path)
    # drift existing weights to the decision date
    if not state.is_empty() and state.as_of:
        prev = pd.Timestamp(state.as_of)
        if prev < d and prev in md.dates:
            r = md.adj_close.loc[d] / md.adj_close.loc[prev] - 1.0
            state.mark_to_market(r.fillna(0.0), d)
    ctx = build_context(md, panel, d, int(cfg.risk.cov_window))
    dec = step(state, ctx, cfg, force=force)
    ranking = rank_table(panel, md, d, top=50)
    out_dir = Path(out) if out else cfg.resolve(cfg.paths.reports_dir) / str(d.date())
    path = write_rebalance_report(out_dir, dec, state, ranking, {"preset": cfg.factors.preset, "weights_used": panel.weights_used})
    if not dry_run:
        state.save(state_path)
    console.print(f"[bold]{d.date()}[/bold] trigger=[cyan]{dec.trigger}[/cyan] exits={len(dec.exits)} harvests={len(dec.harvests)} turnover={dec.turnover:.1%}")
    if dec.trades is not None:
        active = dec.trades[dec.trades["action"] != "HOLD"]
        if len(active):
            _print_df(active.set_index("ticker")[["action", "from_weight", "to_weight", "delta", "price", "reason"]].round(4), "trades")
    _print_df(pd.DataFrame({"weight": state.weights.sort_values(ascending=False)}).round(4), "target portfolio")
    console.print(f"report: {path}")
    from spm.reports.mail import MailError, MailNotConfigured, send_rebalance_email

    try:
        subject = send_rebalance_email(dec, state, dry_run=dry_run)
    except MailNotConfigured as exc:
        console.print(f"[yellow]email skipped:[/yellow] {exc}")
    except MailError as exc:
        console.print(f"[red]email failed:[/red] {exc}")
        raise typer.Exit(1) from exc
    else:
        console.print(f"emailed: {subject}")


@app.command("check-exits")
def check_exits_cmd(
    config: str = typer.Option(None),
    date: str = typer.Option(None),
    out: str = typer.Option(None),
    verbose: bool = typer.Option(False),
):
    """Daily emergency-exit check (trend break, stop-loss, earnings miss). Writes exits.md."""
    cfg = _setup(config, verbose)
    from spm.data.loader import load_market_data
    from spm.factors.engine import FactorEngine
    from spm.portfolio.context import build_context
    from spm.portfolio.exits import check_exits
    from spm.portfolio.rebalance import Decision
    from spm.portfolio.state import PortfolioState
    from spm.reports.report import write_exit_report

    md = load_market_data(cfg)
    panel = FactorEngine(cfg).compute(md)
    d = pd.Timestamp(date) if date else md.dates[-1]
    state = PortfolioState.load(cfg.resolve(cfg.paths.state_file))
    if state.is_empty():
        console.print("no positions; nothing to check")
        raise typer.Exit()
    if state.as_of and pd.Timestamp(state.as_of) < d and pd.Timestamp(state.as_of) in md.dates:
        r = md.adj_close.loc[d] / md.adj_close.loc[pd.Timestamp(state.as_of)] - 1.0
        state.mark_to_market(r.fillna(0.0), d)
    for t, p in state.positions.items():
        p.last_price = float(md.adj_close.loc[d].get(t, float("nan")))
    ctx = build_context(md, panel, d, int(cfg.risk.cov_window))
    exits = check_exits(state, ctx, cfg)
    dec = Decision(date=d, trigger="exit" if exits else "none", exits=exits)
    out_dir = Path(out) if out else cfg.resolve(cfg.paths.reports_dir) / str(d.date())
    path = write_exit_report(out_dir, dec, state)
    if exits:
        console.print(f"[red]{len(exits)} exit signal(s)[/red]: " + ", ".join(f"{e.ticker} ({e.reason})" for e in exits))
        console.print("Run `spm rebalance` to apply the exits and pick replacements.")
    else:
        console.print("[green]no exit signals[/green]")
    console.print(f"report: {path}")


@app.command()
def backtest(
    config: str = typer.Option(None),
    start: str = typer.Option(None),
    end: str = typer.Option(None),
    preset: str = typer.Option(None),
    max_names: int = typer.Option(None),
    interval: int = typer.Option(None, help="rebalance interval days"),
    min_change: float = typer.Option(None, help="min weight change to trade"),
    objective: str = typer.Option(None, help="max_sharpe | mean_cvar"),
    no_fundamentals: bool = typer.Option(False, help="price factors only"),
    backend: str = typer.Option("auto", help="auto | cuda | torch"),
    out: str = typer.Option(None),
    verbose: bool = typer.Option(True),
):
    """Run the daily backtest and write backtest.md, equity.csv, trades.csv, metrics.json."""
    cfg = _setup(config, verbose)
    ov = _overrides(preset, max_names, interval, min_change, objective)
    if ov:
        cfg = load_config(config, ov)
    from spm.backtest.engine import run_backtest
    from spm.data.loader import load_market_data
    from spm.reports.report import write_backtest_report

    md = load_market_data(cfg, with_fundamentals=not no_fundamentals)
    res = run_backtest(cfg, md, start=start, end=end, backend=backend, progress=verbose, use_fundamentals=not no_fundamentals)
    tag = f"backtest_{res.start.date()}_{res.end.date()}_{cfg.factors.preset}_k{cfg.optimizer.max_names}_i{cfg.rebalance.interval_days}"
    out_dir = Path(out) if out else cfg.resolve(cfg.paths.reports_dir) / tag
    path = write_backtest_report(out_dir, res, res.params)
    rows = pd.DataFrame({"strategy": res.metrics, "benchmark": pd.Series(res.benchmark_metrics)})
    _print_df(rows.round(4), f"{res.start.date()} to {res.end.date()}")
    _print_df(res.yearly, "yearly", max_rows=40)
    console.print(f"rebalances={res.n_rebalances} exits={res.n_exits} harvests={res.n_harvests} optimizer={res.timings.get('optimizer', 0):.1f}s total={res.timings.get('total', 0):.1f}s")
    console.print(f"report: {path}")


@app.command()
def sweep(
    config: str = typer.Option(None),
    start: str = typer.Option(None),
    end: str = typer.Option(None),
    workers: int = typer.Option(1, help="parallel processes (each loads data; GPU shared)"),
    out: str = typer.Option(None),
    verbose: bool = typer.Option(True),
):
    """Grid over factor presets / max names / interval / threshold with walk-forward selection."""
    cfg = _setup(config, verbose)
    from spm.backtest.sweep import run_sweep

    out_dir = Path(out) if out else cfg.resolve(cfg.paths.reports_dir) / "sweep"
    table, wf = run_sweep(cfg, start=start, end=end, workers=workers, out_dir=out_dir)
    _print_df(table.round(3), "grid results (full period)", max_rows=100)
    _print_df(wf.round(3), "walk-forward (train-selected per test year)", max_rows=100)
    console.print(f"results: {out_dir}")


if __name__ == "__main__":
    app()
