"""OHLCV price store: wide (dates x tickers) parquet frames with incremental yfinance updates."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]
_YF_FIELD = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "adj_close": "Adj Close",
    "volume": "Volume",
}


def _chunks(items: list[str], n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def download_ohlcv(
    tickers: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    batch_size: int = 100,
    retries: int = 3,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV for many tickers; returns {field: wide DataFrame}."""
    frames: dict[str, list[pd.DataFrame]] = {f: [] for f in FIELDS}
    for batch in _chunks(list(tickers), batch_size):
        raw = None
        for attempt in range(retries):
            try:
                raw = yf.download(
                    batch,
                    start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                    end=None if end is None else pd.Timestamp(end).strftime("%Y-%m-%d"),
                    auto_adjust=False,
                    group_by="column",
                    threads=True,
                    progress=False,
                )
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("download batch failed (%s), retry %d", exc, attempt + 1)
                time.sleep(2 * (attempt + 1))
        if raw is None or raw.empty:
            continue
        if not isinstance(raw.columns, pd.MultiIndex):  # single ticker
            raw.columns = pd.MultiIndex.from_product([raw.columns, batch])
        for f, yf_name in _YF_FIELD.items():
            if yf_name in raw.columns.get_level_values(0):
                sub = raw[yf_name].copy()
                sub.index = pd.to_datetime(sub.index).tz_localize(None)
                frames[f].append(sub)
    out = {}
    for f, parts in frames.items():
        if parts:
            df = pd.concat(parts, axis=1)
            df = df.loc[:, ~df.columns.duplicated()].sort_index()
            out[f] = df.dropna(how="all")
    return out


class PriceStore:
    """Parquet-backed store of wide OHLCV frames."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, pd.DataFrame] = {}

    def _path(self, field: str) -> Path:
        return self.dir / f"{field}.parquet"

    def exists(self) -> bool:
        return self._path("close").exists()

    def get(self, field: str) -> pd.DataFrame:
        if field not in self._cache:
            p = self._path(field)
            self._cache[field] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        return self._cache[field]

    @property
    def close(self) -> pd.DataFrame:
        return self.get("close")

    @property
    def adj_close(self) -> pd.DataFrame:
        return self.get("adj_close")

    @property
    def volume(self) -> pd.DataFrame:
        return self.get("volume")

    def last_date(self) -> pd.Timestamp | None:
        c = self.close
        return None if c.empty else c.index.max()

    def _save(self, field: str, df: pd.DataFrame) -> None:
        df = df.sort_index()
        df.columns = [str(c) for c in df.columns]
        df.to_parquet(self._path(field))
        self._cache[field] = df

    def merge(self, new: dict[str, pd.DataFrame]) -> None:
        """Merge freshly downloaded frames into the store.

        New non-null values win; cells the download did not return (NaN, e.g. a
        rate-limited or partially failed batch) never overwrite existing data.
        """
        for field, df in new.items():
            old = self.get(field)
            merged = df if old.empty else df.combine_first(old)
            self._save(field, merged)

    def seed_from_csv(self, csv_path: Path) -> int:
        """Seed close/adj_close from a wide CSV (Date, tickers...) when the store is empty.

        The seed only gives Close, so it is used as a fallback for tickers that Yahoo
        fails to return; a full download is still performed by ``update``.
        """
        if not Path(csv_path).exists():
            return 0
        seed = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        seed.index = pd.to_datetime(seed.index).tz_localize(None)
        seed = seed.sort_index()
        n = 0
        for field in ("close", "adj_close"):
            cur = self.get(field)
            if cur.empty:
                self._save(field, seed.copy())
                n = len(seed.columns)
            else:
                filled = cur.combine_first(seed)
                self._save(field, filled)
        return n

    def update(
        self,
        tickers: list[str],
        start: str,
        batch_size: int = 100,
        full_refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Incrementally update: new tickers get full history; existing get the tail."""
        tickers = [str(t) for t in tickers]
        # a ticker counts as "existing" only if it has full OHLCV history (the CSV
        # seed only provides close, so seeded names still get a full download)
        vol = self.get("volume")
        have = set(vol.columns[vol.notna().sum() > 250]) if not vol.empty else set()
        last = vol.index.max() if not vol.empty else None
        new_names = [t for t in tickers if t not in have]
        existing = [t for t in tickers if t in have]
        downloaded: dict[str, pd.DataFrame] = {}

        def _merge_into(dl: dict[str, pd.DataFrame]) -> None:
            for f, df in dl.items():
                downloaded[f] = df if f not in downloaded else pd.concat([downloaded[f], df], axis=1)

        if full_refresh or last is None:
            _merge_into(download_ohlcv(tickers, start, batch_size=batch_size))
        else:
            if new_names:
                _merge_into(download_ohlcv(new_names, start, batch_size=batch_size))
            if existing:
                tail_start = (last - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
                _merge_into(download_ohlcv(existing, tail_start, batch_size=batch_size))
        if downloaded:
            self.merge(downloaded)
        # retry names that still have a short history (a failed batch member)
        vol = self.get("volume")
        short = [t for t in tickers if t not in vol.columns or vol[t].notna().sum() < 250]
        if short and not full_refresh:
            log.info("retrying %d tickers with short history", len(short))
            retry = download_ohlcv(short, start, batch_size=min(batch_size, 25))
            if retry:
                self.merge(retry)
                for f, df in retry.items():
                    downloaded[f] = df if f not in downloaded else pd.concat([downloaded[f], df], axis=1)
        return downloaded

    def returns(self, field: str = "adj_close") -> pd.DataFrame:
        px = self.get(field)
        return px.pct_change(fill_method=None)

    def aligned(self, tickers: list[str] | None = None, start=None, end=None) -> dict[str, pd.DataFrame]:
        """Return close/adj_close/volume aligned on common dates and tickers."""
        out = {}
        cols = None
        for f in ("close", "adj_close", "volume"):
            df = self.get(f)
            if tickers is not None:
                df = df.reindex(columns=[t for t in tickers if t in df.columns])
            if start is not None:
                df = df.loc[df.index >= pd.Timestamp(start)]
            if end is not None:
                df = df.loc[df.index <= pd.Timestamp(end)]
            cols = df.columns if cols is None else cols.intersection(df.columns)
            out[f] = df
        idx = out["close"].index
        for f in out:
            out[f] = out[f].reindex(index=idx, columns=cols)
        # ffill small gaps in prices only (not volume)
        for f in ("close", "adj_close"):
            out[f] = out[f].ffill(limit=5)
        out["volume"] = out["volume"].fillna(0.0)
        return out


def ensure_adj_close(store: PriceStore) -> pd.DataFrame:
    """adj_close with close fallback for any cells missing adjusted data."""
    adj = store.adj_close
    close = store.close
    if adj.empty:
        return close
    return adj.combine_first(close.reindex(columns=adj.columns))


def risk_free_series(ticker: str, start: str, fallback: float) -> pd.Series:
    """Daily annualised risk-free rate from a yield index (percent) with fallback."""
    try:
        raw = yf.download(ticker, start=start, progress=False, auto_adjust=False)
        s = raw["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        rf = (s / 100.0).ffill().clip(lower=0.0)
        return rf.rename("rf")
    except Exception as exc:  # noqa: BLE001
        log.warning("risk-free download failed (%s); using fallback %.3f", exc, fallback)
        return pd.Series(dtype=float, name="rf")


def rf_for_dates(rf: pd.Series, index: pd.DatetimeIndex, fallback: float) -> pd.Series:
    if rf is None or rf.empty:
        return pd.Series(fallback, index=index, name="rf")
    return rf.reindex(index).ffill().bfill().fillna(fallback).astype(float)


def shares_outstanding_from_info(info: pd.DataFrame) -> pd.Series:
    if info is None or info.empty or "shares_outstanding" not in info:
        return pd.Series(dtype=float)
    return info["shares_outstanding"].astype(float)


__all__ = [
    "PriceStore",
    "download_ohlcv",
    "ensure_adj_close",
    "risk_free_series",
    "rf_for_dates",
    "shares_outstanding_from_info",
    "FIELDS",
]
