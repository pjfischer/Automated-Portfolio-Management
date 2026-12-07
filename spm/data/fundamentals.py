"""Fundamentals from yfinance.

Two stores:

* ``snapshots/<date>.parquet``: one row per ticker captured on a run date from
  ``Ticker.info``, ``eps_trend``, ``eps_revisions``, ``revenue_estimate`` and
  ``earnings_history``. Each run appends a dated snapshot, so over time this
  becomes our own point-in-time history (yfinance itself only exposes "now").
* ``quarterly.parquet`` / ``annual.parquet``: statement items (revenue, gross
  profit, net income, diluted EPS, free cash flow, equity, debt) per ticker and
  period end. ``spm update-data`` fills these from Financial Modeling Prep when
  ``FMP_API_KEY`` is set (filing date included), and keeps older rows already
  stored. yfinance is the fallback.

``quarterly_metrics`` turns the quarterly table into dated TTM metrics that
become *available* ``report_lag_days`` after period end, which is what the
backtest uses to avoid lookahead.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from spm.data.fmp import FMPPlanError, FMPSymbolError

log = logging.getLogger(__name__)

INFO_FIELDS = {
    "market_cap": "marketCap",
    "shares_outstanding": "sharesOutstanding",
    "sector_yf": "sector",
    "industry_yf": "industry",
    "roe": "returnOnEquity",
    "gross_margin": "grossMargins",
    "revenue_growth": "revenueGrowth",
    "earnings_growth": "earningsGrowth",
    "free_cashflow": "freeCashflow",
    "debt_to_equity": "debtToEquity",
    "forward_eps": "forwardEps",
    "trailing_eps": "trailingEps",
    "average_volume": "averageVolume",
    "price": "regularMarketPrice",
}

INCOME_ROWS = {
    "revenue": "Total Revenue",
    "gross_profit": "Gross Profit",
    "net_income": "Net Income",
    "eps_diluted": "Diluted EPS",
}
CASHFLOW_ROWS = {"fcf": "Free Cash Flow", "ocf": "Operating Cash Flow"}
BALANCE_ROWS = {"equity": "Stockholders Equity", "total_debt": "Total Debt"}


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def _row(df: pd.DataFrame | None, name: str) -> pd.Series | None:
    if df is None or df.empty or name not in df.index:
        return None
    return df.loc[name]


def eps_revision(current, previous, positive_base: bool = False) -> float | None:
    """Percent change in an EPS estimate.

    A prior estimate of zero is undefined. When ``positive_base`` is set, a
    negative prior estimate is also left missing: dividing by a negative base
    flips the sign, so a cut looks like an upgrade.
    """
    if current is None or previous is None or pd.isna(current) or pd.isna(previous):
        return None
    try:
        current_f = float(current)
        previous_f = float(previous)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(current_f) or not np.isfinite(previous_f) or previous_f == 0.0:
        return None
    if positive_base and previous_f < 0.0:
        return None
    return current_f / previous_f - 1.0


def fetch_snapshot_row(ticker: str) -> dict:
    """Live point-in-time snapshot for one ticker."""
    t = yf.Ticker(ticker)
    info = _safe(lambda: t.info, {}) or {}
    row: dict = {"ticker": ticker}
    for k, yk in INFO_FIELDS.items():
        row[k] = info.get(yk)

    trend = _safe(lambda: t.eps_trend)
    if trend is not None and not trend.empty:
        for per, tag in (("0y", "fy0"), ("+1y", "fy1"), ("0q", "q0")):
            if per in trend.index:
                cur = trend.loc[per].get("current")
                for ago in ("30daysAgo", "90daysAgo"):
                    old = trend.loc[per].get(ago)
                    # Next-year 30-day change is the revisions factor. A negative base is not a usable percent.
                    change = eps_revision(cur, old, positive_base=(tag == "fy1" and ago == "30daysAgo"))
                    if change is not None:
                        row[f"eps_rev_{tag}_{ago[:2]}d"] = change
    rev = _safe(lambda: t.eps_revisions)
    if rev is not None and not rev.empty:
        for per, tag in (("0y", "fy0"), ("+1y", "fy1")):
            if per in rev.index:
                r = rev.loc[per]
                up = float(r.get("upLast30days") or 0)
                dn = float(r.get("downLast30days") or 0)
                row[f"rev_updown_{tag}"] = (up - dn) / max(up + dn, 1.0)
    est = _safe(lambda: t.revenue_estimate)
    if est is not None and not est.empty and "0q" in est.index:
        row["rev_est_0q_avg"] = est.loc["0q"].get("avg")
        row["rev_est_0q_growth"] = est.loc["0q"].get("growth")
    hist = _safe(lambda: t.earnings_history)
    if hist is not None and not hist.empty:
        last = hist.dropna(subset=["epsActual"]).tail(1)
        if not last.empty:
            row["last_eps_surprise"] = float(last["surprisePercent"].iloc[0])
            row["last_eps_quarter"] = pd.Timestamp(last.index[0])
            row["eps_surprise_mean4"] = float(hist["surprisePercent"].tail(4).mean())
    return row


def fetch_quarterly_rows(ticker: str) -> pd.DataFrame:
    """Quarterly statement items (long: ticker, period_end, item columns)."""
    return _fetch_statement_rows(ticker, annual=False)


def fetch_annual_rows(ticker: str) -> pd.DataFrame:
    """Annual statement items; yfinance returns ~4 fiscal years, extending history."""
    return _fetch_statement_rows(ticker, annual=True)


def _fetch_statement_rows(ticker: str, annual: bool) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    if annual:
        inc = _safe(lambda: t.income_stmt)
        cf = _safe(lambda: t.cashflow)
        bs = _safe(lambda: t.balance_sheet)
    else:
        inc = _safe(lambda: t.quarterly_income_stmt)
        cf = _safe(lambda: t.quarterly_cashflow)
        bs = _safe(lambda: t.quarterly_balance_sheet)
    data: dict[str, pd.Series] = {}
    for key, name in INCOME_ROWS.items():
        s = _row(inc, name)
        if s is not None:
            data[key] = s
    for key, name in CASHFLOW_ROWS.items():
        s = _row(cf, name)
        if s is not None:
            data[key] = s
    for key, name in BALANCE_ROWS.items():
        s = _row(bs, name)
        if s is not None:
            data[key] = s
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "period_end"
    df = df.reset_index()
    df.insert(0, "ticker", ticker)
    df = df.dropna(subset=["period_end"])
    return df.astype({c: float for c in df.columns if c not in ("ticker", "period_end")})


class FundamentalsStore:
    def __init__(self, directory: Path, workers: int = 8):
        self.dir = Path(directory)
        self.snap_dir = self.dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.quarterly_path = self.dir / "quarterly.parquet"
        self.annual_path = self.dir / "annual.parquet"
        self.workers = workers

    # --- snapshots -----------------------------------------------------
    def snapshot_dates(self) -> list[pd.Timestamp]:
        return sorted(pd.Timestamp(p.stem) for p in self.snap_dir.glob("*.parquet"))

    MIN_SNAPSHOT_COVERAGE = 0.5  # fraction of tickers with a market cap for a snapshot to count

    def latest_snapshot(self, as_of: pd.Timestamp | None = None) -> pd.DataFrame | None:
        """Most recent snapshot that actually contains data (empty ones are skipped)."""
        dates = self.snapshot_dates()
        if as_of is not None:
            dates = [d for d in dates if d <= pd.Timestamp(as_of)]
        for d in reversed(dates):
            df = pd.read_parquet(self.snap_dir / f"{d.date()}.parquet")
            if "market_cap" in df and df["market_cap"].notna().mean() >= self.MIN_SNAPSHOT_COVERAGE:
                return df.set_index("ticker")
        return None

    def take_snapshot(self, tickers: list[str], date: pd.Timestamp | None = None) -> pd.DataFrame:
        date = pd.Timestamp(date or pd.Timestamp.today().normalize())
        rows = self._parallel(fetch_snapshot_row, tickers, "snapshot")
        df = pd.DataFrame([r for r in rows if r])
        df["as_of"] = date
        coverage = df["market_cap"].notna().mean() if "market_cap" in df and len(df) else 0.0
        if coverage < self.MIN_SNAPSHOT_COVERAGE:
            log.warning(
                "snapshot %s discarded: only %.0f%% of tickers returned fundamentals (Yahoo rate limit?); "
                "the previous snapshot stays in use",
                date.date(), 100 * coverage,
            )
            prev = self.latest_snapshot()
            return prev if prev is not None else df.set_index("ticker")
        df.to_parquet(self.snap_dir / f"{date.date()}.parquet", index=False)
        log.info("snapshot %s: %d tickers", date.date(), len(df))
        return df.set_index("ticker")

    # --- statements ----------------------------------------------------
    def quarterly(self) -> pd.DataFrame:
        return self._read(self.quarterly_path)

    def annual(self) -> pd.DataFrame:
        return self._read(self.annual_path)

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    def update_quarterly(self, tickers: list[str], fetch=None) -> pd.DataFrame:
        return self._update_statements(tickers, fetch or fetch_quarterly_rows, self.quarterly_path, "quarterly")

    def update_annual(self, tickers: list[str], fetch=None) -> pd.DataFrame:
        return self._update_statements(tickers, fetch or fetch_annual_rows, self.annual_path, "annual")

    def _update_statements(self, tickers, fetch, path: Path, label: str) -> pd.DataFrame:
        merged = self._read(path)
        batch: list[pd.DataFrame] = []

        def flush() -> None:
            nonlocal merged
            frames = [f for f in batch if f is not None and not f.empty]
            batch.clear()
            if not frames:
                return
            merged = _merge_statement_rows(merged, pd.concat(frames, ignore_index=True))
            if not merged.empty:
                merged.to_parquet(path, index=False)

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(fetch, t): t for t in tickers}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    batch.append(fut.result())
                except FMPSymbolError:
                    continue
                except FMPPlanError as exc:
                    log.warning("%s stopped at %s: %s", label, futs[fut], exc)
                    for pending in futs:
                        pending.cancel()
                    break
                except Exception as exc:  # noqa: BLE001
                    log.debug("%s failed for %s: %s", label, futs[fut], exc)
                if len(batch) >= 40:
                    flush()
                if i % 100 == 0:
                    log.info("%s: %d/%d", label, i, len(tickers))
            else:
                flush()
                log.info("%s store: %d rows", label, len(merged))
                return merged
        flush()
        log.info("%s store: %d rows (partial)", label, len(merged))
        return merged

    def _parallel(self, fn, tickers, label):
        out = []
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(fn, t): t for t in tickers}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    out.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    log.debug("%s failed for %s: %s", label, futs[fut], exc)
                if i % 100 == 0:
                    log.info("%s: %d/%d", label, i, len(tickers))
        return out


# --- derived, dated metrics -----------------------------------------------

def quarterly_metrics(q: pd.DataFrame, report_lag_days: int = 45, periods_per_year: int = 4) -> pd.DataFrame:
    """Trailing-twelve-month metrics per (ticker, period_end) with an ``available`` date.

    Works for quarterly tables (``periods_per_year=4``) and annual tables
    (``periods_per_year=1``, use ``report_lag_days`` ~ 90).

    Columns: roe, gross_margin, fcf_growth, revenue_growth, eps_growth,
    debt_to_equity, revenue, eps_diluted, plus ``*_q`` single-period YoY fallbacks.
    """
    if q is None or q.empty:
        return pd.DataFrame()
    q = q.sort_values(["ticker", "period_end"]).copy()
    g = q.groupby("ticker", group_keys=False)
    ppy = periods_per_year

    def ttm(col):
        if col not in q:
            return pd.Series(np.nan, index=q.index)
        if ppy == 1:
            return q[col]
        return g[col].transform(lambda s: s.rolling(ppy, min_periods=ppy).sum())

    rev_ttm = ttm("revenue")
    gp_ttm = ttm("gross_profit")
    ni_ttm = ttm("net_income")
    eps_ttm = ttm("eps_diluted")
    fcf_ttm = ttm("fcf")
    out = pd.DataFrame({"ticker": q["ticker"], "period_end": q["period_end"]})
    out["revenue"] = q.get("revenue")
    out["eps_diluted"] = q.get("eps_diluted")
    out["gross_margin"] = gp_ttm / rev_ttm.replace(0, np.nan)
    if "equity" in q:
        eq_avg = g["equity"].transform(lambda s: s.rolling(ppy, min_periods=min(2, ppy)).mean())
        out["roe"] = ni_ttm / eq_avg.replace(0, np.nan)
        if "total_debt" in q:
            out["debt_to_equity"] = q["total_debt"] / q["equity"].replace(0, np.nan)

    def yoy(s_ttm: pd.Series) -> pd.Series:
        prev = s_ttm.groupby(q["ticker"]).shift(ppy)
        return (s_ttm - prev) / prev.abs().replace(0, np.nan)

    out["revenue_growth"] = yoy(rev_ttm)
    out["eps_growth"] = yoy(eps_ttm)
    out["fcf_growth"] = yoy(fcf_ttm)
    # single-period YoY fallbacks when fewer than 2*ppy periods are available
    for col, name in (("revenue", "revenue_growth_q"), ("eps_diluted", "eps_growth_q"), ("fcf", "fcf_growth_q")):
        if col in q:
            prev_q = g[col].shift(ppy)
            out[name] = (q[col] - prev_q) / prev_q.abs().replace(0, np.nan)
    lag = pd.to_datetime(out["period_end"]) + pd.Timedelta(days=report_lag_days)
    if "filed" in q.columns:
        filed = pd.to_datetime(q["filed"], errors="coerce")
        # align to `out` (same row order as `q`) and ignore unusable timestamps
        filed.index = out.index
        out["available"] = filed.where(filed.notna(), lag)
    else:
        out["available"] = lag
    return out.reset_index(drop=True)


def _merge_statement_rows(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """New rows replace the same ticker and period end. Older history is kept."""
    if old is None or old.empty:
        return new
    if new is None or new.empty:
        return old
    merged = pd.concat([old, new], ignore_index=True)
    return merged.sort_values(["ticker", "period_end"]).drop_duplicates(["ticker", "period_end"], keep="last")


def as_of_panel(metrics: pd.DataFrame, field: str, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Wide (dates x tickers) panel of the latest ``field`` available at each date."""
    panel = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=float)
    if metrics is None or metrics.empty or field not in metrics:
        return panel
    m = metrics.dropna(subset=[field]).sort_values("available")
    for tkr, grp in m.groupby("ticker"):
        if tkr not in panel.columns:
            continue
        s = pd.Series(grp[field].values, index=pd.DatetimeIndex(grp["available"]))
        s = s[~s.index.duplicated(keep="last")]
        panel[tkr] = s.reindex(dates.union(s.index)).ffill().reindex(dates).values
    return panel


def snapshot_point_in_time(store: FundamentalsStore, field: str, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Panel built from dated snapshots (fields like eps revisions that have no statement history)."""
    panel = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=float)
    snaps = store.snapshot_dates()
    if not snaps:
        return panel
    pieces = []
    for d in snaps:
        df = pd.read_parquet(store.snap_dir / f"{d.date()}.parquet")
        if field in df:
            s = df.set_index("ticker")[field].reindex(tickers)
            s.name = d
            pieces.append(s)
    if not pieces:
        return panel
    wide = pd.concat(pieces, axis=1).T
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.reindex(dates.union(wide.index)).ffill().reindex(dates).astype(float)


def revenue_surprises(store: FundamentalsStore, quarterly: pd.DataFrame) -> pd.DataFrame:
    """Compare reported quarterly revenue against the estimate we snapshotted before the report.

    Returns long frame: ticker, period_end, estimate, actual, surprise.
    Only possible once snapshots pre-date reported quarters.
    """
    snaps = store.snapshot_dates()
    if not snaps or quarterly is None or quarterly.empty or "revenue" not in quarterly:
        return pd.DataFrame(columns=["ticker", "period_end", "estimate", "actual", "surprise"])
    est_rows = []
    for d in snaps:
        df = pd.read_parquet(store.snap_dir / f"{d.date()}.parquet")
        if "rev_est_0q_avg" in df:
            sub = df[["ticker", "rev_est_0q_avg"]].dropna()
            sub["as_of"] = d
            est_rows.append(sub)
    if not est_rows:
        return pd.DataFrame(columns=["ticker", "period_end", "estimate", "actual", "surprise"])
    est = pd.concat(est_rows, ignore_index=True)
    out = []
    q = quarterly.dropna(subset=["revenue"])
    for (tkr, pe), grp in q.groupby(["ticker", "period_end"]):
        actual = float(grp["revenue"].iloc[-1])
        # the "current quarter" estimate captured in the ~90 days before period end
        window = est[(est["ticker"] == tkr) & (est["as_of"] <= pe) & (est["as_of"] > pe - pd.Timedelta(days=95))]
        if window.empty:
            continue
        e = float(window.sort_values("as_of")["rev_est_0q_avg"].iloc[-1])
        if e <= 0:
            continue
        out.append({"ticker": tkr, "period_end": pe, "estimate": e, "actual": actual, "surprise": actual / e - 1.0})
    return pd.DataFrame(out, columns=["ticker", "period_end", "estimate", "actual", "surprise"])
