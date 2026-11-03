"""Universe construction: S&P 500 + NASDAQ 100 constituents, sector map, liquidity filters."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_NDX = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"

# ICB industry (used on the NASDAQ-100 page) -> GICS sector (approximate)
ICB_TO_GICS = {
    "Technology": "Information Technology",
    "Health Care": "Health Care",
    "Financials": "Financials",
    "Consumer Discretionary": "Consumer Discretionary",
    "Consumer Staples": "Consumer Staples",
    "Telecommunications": "Communication Services",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
    "Basic Materials": "Materials",
}
_HEADERS = {"User-Agent": "Mozilla/5.0 (spark-portfolio-manager)"}

# yfinance sector names -> GICS names used in sector caps
YF_TO_GICS = {
    "Technology": "Information Technology",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Communication Services": "Communication Services",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
    "Basic Materials": "Materials",
}


def normalize_ticker(sym: str) -> str:
    """Wikipedia uses BRK.B; yfinance uses BRK-B."""
    return str(sym).strip().upper().replace(".", "-")


def _read_tables(url: str) -> list[pd.DataFrame]:
    html = requests.get(url, headers=_HEADERS, timeout=30).text
    return pd.read_html(io.StringIO(html))


def _pick_table(tables: list[pd.DataFrame], min_rows: int) -> pd.DataFrame:
    for tb in tables:
        cols = [str(c) for c in tb.columns]
        if len(tb) >= min_rows and any(c in ("Symbol", "Ticker") for c in cols):
            return tb
    raise RuntimeError("constituent table not found")


def fetch_sp500() -> pd.DataFrame:
    tb = _pick_table(_read_tables(WIKI_SP500), 400)
    out = pd.DataFrame(
        {
            "ticker": tb["Symbol"].map(normalize_ticker),
            "name": tb["Security"],
            "sector": tb["GICS Sector"],
            "industry": tb.get("GICS Sub-Industry"),
            "source": "sp500",
        }
    )
    return out


def fetch_ndx100() -> pd.DataFrame:
    tb = _pick_table(_read_tables(WIKI_NDX), 90)
    sym_col = "Ticker" if "Ticker" in tb.columns else "Symbol"
    name_col = "Company" if "Company" in tb.columns else tb.columns[0]
    sector_col = next((c for c in tb.columns if "GICS Sector" in str(c) or "ICB Industry" in str(c)), None)
    ind_col = next((c for c in tb.columns if "Sub-Industry" in str(c) or "Subsector" in str(c)), None)
    sector = tb[sector_col] if sector_col else pd.Series(np.nan, index=tb.index)
    if sector_col and "ICB" in str(sector_col):
        sector = sector.map(lambda s: ICB_TO_GICS.get(str(s).strip(), np.nan))
    out = pd.DataFrame(
        {
            "ticker": tb[sym_col].map(normalize_ticker),
            "name": tb[name_col],
            "sector": sector,
            "industry": tb[ind_col] if ind_col else np.nan,
            "source": "ndx100",
        }
    )
    return out


def build_constituents(sources: list[str]) -> pd.DataFrame:
    frames = []
    if "sp500" in sources:
        frames.append(fetch_sp500())
    if "ndx100" in sources:
        frames.append(fetch_ndx100())
    df = pd.concat(frames, ignore_index=True)
    # keep first occurrence (S&P row has the richer GICS fields), union of sources
    src = df.groupby("ticker")["source"].agg(lambda s: "+".join(sorted(set(s))))
    df = df.drop_duplicates("ticker").set_index("ticker")
    df["source"] = src
    df["sector"] = df["sector"].fillna("Unknown")
    df = dedupe_share_classes(df)
    return df.sort_index()


def dedupe_share_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one listing per company (e.g. GOOGL/GOOG, FOXA/FOX, NWSA/NWS).

    Rows whose name differs only by a "(Class X)" suffix are collapsed; the
    Class A row is preferred, otherwise the first ticker alphabetically.
    """
    base = df["name"].astype(str).str.replace(r"\s*\((Class|class)\s+[A-Z]\)\s*", "", regex=True).str.strip()
    is_a = df["name"].astype(str).str.contains(r"\(Class A\)", regex=True)
    tmp = df.assign(_base=base, _pref=(~is_a).astype(int)).reset_index()
    tmp = tmp.sort_values(["_base", "_pref", "ticker"])
    keep = tmp.drop_duplicates("_base", keep="first")["ticker"]
    return df.loc[sorted(keep)]


class Universe:
    """Cached constituent table with sector lookup."""

    def __init__(self, path: Path, sources: list[str]):
        self.path = Path(path)
        self.sources = sources
        self._df: pd.DataFrame | None = None

    def load(self, refresh: bool = False) -> pd.DataFrame:
        if self._df is not None and not refresh:
            return self._df
        if self.path.exists() and not refresh:
            self._df = pd.read_parquet(self.path)
        else:
            self._df = build_constituents(self.sources)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._df.to_parquet(self.path)
            log.info("saved %d constituents to %s", len(self._df), self.path)
        return self._df

    @property
    def tickers(self) -> list[str]:
        return list(self.load().index)

    def sector_map(self) -> pd.Series:
        return self.load()["sector"]

    def update_sectors_from_fundamentals(self, sectors: pd.Series) -> None:
        """Fill unknown sectors using yfinance ``info['sector']`` (mapped to GICS)."""
        df = self.load()
        fill = sectors.map(lambda s: YF_TO_GICS.get(s, s)).reindex(df.index)
        mask = df["sector"].isna() | (df["sector"] == "Unknown")
        df.loc[mask, "sector"] = fill[mask]
        df["sector"] = df["sector"].fillna("Unknown")
        self._df = df
        df.to_parquet(self.path)


def liquidity_mask(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    shares_outstanding: pd.Series | None,
    min_price: float,
    min_avg_dollar_volume: float,
    min_market_cap: float,
    adv_window: int = 60,
) -> pd.DataFrame:
    """Boolean (dates x tickers) eligibility mask from price, dollar volume, and cap.

    Market cap is approximated as close * current shares outstanding; when shares
    are unavailable for a ticker the cap test is skipped for that name.
    """
    dollar_vol = (close * volume).rolling(adv_window, min_periods=adv_window // 2).mean()
    mask = (close > min_price) & (dollar_vol > min_avg_dollar_volume)
    if shares_outstanding is not None and len(shares_outstanding):
        shares = shares_outstanding.reindex(close.columns)
        cap = close.mul(shares, axis=1)
        cap_ok = (cap > min_market_cap) | shares.isna().values[None, :]
        mask &= cap_ok
    return mask.fillna(False)
