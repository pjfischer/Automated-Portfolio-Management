"""Glue between config, stores, and the aligned panels consumed by the engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from spm.config import Config
from spm.data.fmp import FMPClient, fmp_api_key, tickers_due
from spm.data.fundamentals import FundamentalsStore, as_of_panel, quarterly_metrics, snapshot_point_in_time
from spm.data.sentiment import news_point_in_time, update_news_sentiment
from spm.data.prices import PriceStore, ensure_adj_close, rf_for_dates, risk_free_series
from spm.data.universe import Universe, liquidity_mask

log = logging.getLogger(__name__)

FUNDAMENTAL_FIELDS = ["roe", "gross_margin", "fcf_growth", "revenue_growth", "eps_growth", "debt_to_equity"]
SNAPSHOT_FIELDS = ["eps_rev_fy1_30d", "eps_rev_fy0_30d", "rev_updown_fy1", "last_eps_surprise", "market_cap"]


@dataclass
class MarketData:
    close: pd.DataFrame
    adj_close: pd.DataFrame
    volume: pd.DataFrame
    benchmark: pd.Series  # adj close of SPY
    rf: pd.Series  # annualised risk-free by date
    sectors: pd.Series  # ticker -> GICS sector
    eligible: pd.DataFrame  # dates x tickers liquidity mask
    fundamentals: dict[str, pd.DataFrame] = field(default_factory=dict)  # field -> dates x tickers
    snapshot: pd.DataFrame | None = None  # latest live snapshot indexed by ticker

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index


def stores(cfg: Config) -> tuple[Universe, PriceStore, FundamentalsStore]:
    data_dir = cfg.resolve(cfg.paths.data_dir)
    uni = Universe(data_dir / "universe" / "constituents.parquet", list(cfg.data.universe_sources))
    prices = PriceStore(data_dir / "prices")
    funds = FundamentalsStore(data_dir / "fundamentals")
    return uni, prices, funds


def update_all(cfg: Config, refresh_universe: bool = False, fundamentals: bool = True, full_refresh: bool = False) -> dict:
    """Download/refresh everything. Returns a small summary dict."""
    uni, prices, funds = stores(cfg)
    df = uni.load(refresh=refresh_universe)
    tickers = list(df.index)
    extra = [cfg.data.benchmark]
    summary: dict = {"universe": len(tickers)}

    if not prices.exists():
        n = prices.seed_from_csv(cfg.resolve(cfg.paths.seed_prices_csv))
        summary["seeded"] = n
    dl = prices.update(tickers + extra, cfg.data.start_date, cfg.data.download_batch_size, full_refresh=full_refresh)
    summary["price_last_date"] = str(prices.last_date().date()) if prices.last_date() is not None else None
    summary["downloaded_cols"] = int(dl["close"].shape[1]) if "close" in dl else 0

    rf = risk_free_series(cfg.data.risk_free_ticker, cfg.data.start_date, cfg.data.rf_fallback)
    if not rf.empty:
        rf.to_frame().to_parquet(prices.dir / "rf.parquet")

    if fundamentals:
        snap = funds.take_snapshot(tickers)
        if "sector_yf" in snap:
            uni.update_sectors_from_fundamentals(snap["sector_yf"].dropna())
        fetch_q, fetch_a, client = _statement_fetchers(cfg)
        stale_days = int((cfg.data.get("fmp") or {}).get("stale_days", 100))
        due_q = tickers_due(funds.quarterly(), tickers, stale_days) if fetch_q else list(tickers)
        due_a = tickers_due(funds.annual(), tickers, stale_days) if fetch_a else list(tickers)
        log.info("statements due: %d quarterly, %d annual (of %d)", len(due_q), len(due_a), len(tickers))
        if client is None:
            q = funds.update_quarterly(due_q, fetch=fetch_q) if due_q else funds.quarterly()
            a = funds.update_annual(due_a, fetch=fetch_a) if due_a else funds.annual()
        else:
            # Quarterly and annual for the same names travel together, so a request-cap
            # stop leaves finished names complete instead of quarterly-only.
            due_q_set, due_a_set = set(due_q), set(due_a)
            order = [t for t in tickers if t in due_q_set or t in due_a_set]
            for start in range(0, len(order), 25):
                chunk = order[start:start + 25]
                q_chunk = [t for t in chunk if t in due_q_set]
                a_chunk = [t for t in chunk if t in due_a_set]
                if q_chunk:
                    funds.update_quarterly(q_chunk, fetch=fetch_q)
                if client.stopped.is_set():
                    log.warning("FMP request cap reached after quarterly; rerun update-data once it resets")
                    break
                if a_chunk:
                    funds.update_annual(a_chunk, fetch=fetch_a)
                if client.stopped.is_set():
                    log.warning("FMP request cap reached; rerun update-data once it resets")
                    break
            if client.skipped:
                log.warning("FMP plan has no statements for: %s", ", ".join(client.skipped))
            q, a = funds.quarterly(), funds.annual()
        summary["snapshot_rows"] = len(snap)
        summary["quarterly_rows"] = len(q)
        summary["annual_rows"] = len(a)
        sent = update_news_sentiment(cfg, tickers, client)
        summary["news_sentiment"] = int(sent["news_sentiment"].notna().sum()) if not sent.empty else 0
    return summary


def _statement_fetchers(cfg: Config):
    """FMP income, balance sheet and cash flow when a key is configured, else yfinance."""
    source = str(cfg.data.get("statement_source", "yfinance"))
    key = fmp_api_key()
    if source == "fmp" and key:
        fmp_cfg = cfg.data.get("fmp") or {}
        client = FMPClient(
            key,
            base_url=str(fmp_cfg.get("base_url", "https://financialmodelingprep.com/stable")),
            limit=int(fmp_cfg.get("limit", 5)),
            min_interval_s=float(fmp_cfg.get("min_interval_s", 0.08)),
        )
        log.info("financial statements: Financial Modeling Prep (limit %s per statement)", client.limit)
        return (
            lambda ticker: client.statements(ticker, annual=False),
            lambda ticker: client.statements(ticker, annual=True),
            client,
        )
    if source == "fmp":
        log.warning("statement_source is fmp but FMP_API_KEY is not set; using yfinance statements")
    return None, None, None


def fundamental_panels(funds: FundamentalsStore, dates: pd.DatetimeIndex, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Point-in-time fundamental panels: quarterly TTM first, then single-quarter
    YoY, then annual statements as the long-history fallback."""
    qm = quarterly_metrics(funds.quarterly(), report_lag_days=45, periods_per_year=4)
    am = quarterly_metrics(funds.annual(), report_lag_days=90, periods_per_year=1)
    out: dict[str, pd.DataFrame] = {}
    for f in FUNDAMENTAL_FIELDS:
        panel = as_of_panel(qm, f, dates, tickers)
        if f in ("revenue_growth", "eps_growth", "fcf_growth"):
            panel = panel.combine_first(as_of_panel(qm, f + "_q", dates, tickers))
        panel = panel.combine_first(as_of_panel(am, f, dates, tickers))
        out[f] = panel
    for f in SNAPSHOT_FIELDS:
        out[f] = snapshot_point_in_time(funds, f, dates, tickers)
    out["news_sentiment"] = news_point_in_time(funds.dir / "news", dates, tickers)
    return out


def load_market_data(cfg: Config, start=None, end=None, with_fundamentals: bool = True) -> MarketData:
    uni, prices, funds = stores(cfg)
    df = uni.load()
    tickers = [t for t in df.index if t in prices.close.columns]
    bench = cfg.data.benchmark

    adj_all = ensure_adj_close(prices)
    panels = prices.aligned(tickers, start=start, end=end)
    adj = adj_all.reindex(index=panels["close"].index, columns=panels["close"].columns).ffill(limit=5)
    benchmark = adj_all[bench].reindex(panels["close"].index).ffill() if bench in adj_all else pd.Series(dtype=float)

    rf_path = prices.dir / "rf.parquet"
    rf_raw = pd.read_parquet(rf_path)["rf"] if rf_path.exists() else pd.Series(dtype=float)
    rf = rf_for_dates(rf_raw, panels["close"].index, cfg.data.rf_fallback)

    snapshot = funds.latest_snapshot()
    shares = snapshot["shares_outstanding"].astype(float) if snapshot is not None and "shares_outstanding" in snapshot else None
    eligible = liquidity_mask(
        panels["close"],
        panels["volume"],
        shares,
        cfg.universe.min_price,
        cfg.universe.min_avg_dollar_volume,
        cfg.universe.min_market_cap,
        cfg.universe.adv_window,
    )

    fundamentals: dict[str, pd.DataFrame] = {}
    if with_fundamentals:
        fundamentals = fundamental_panels(funds, panels["close"].index, tickers)

    return MarketData(
        close=panels["close"],
        adj_close=adj,
        volume=panels["volume"],
        benchmark=benchmark,
        rf=rf,
        sectors=df["sector"].reindex(tickers).fillna("Unknown"),
        eligible=eligible,
        fundamentals=fundamentals,
        snapshot=snapshot,
    )
