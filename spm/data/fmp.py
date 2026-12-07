"""Financial statement client for Financial Modeling Prep.

The API key is read from ``FMP_API_KEY`` or from a ``.env`` file in the project
root. It is never stored in the committed config. This subscription returns at
most five quarterly and five annual statements per ticker, and rejects
multi-symbol and bulk endpoints, so each statement is fetched on its own.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests

from spm.config import PROJECT_ROOT

log = logging.getLogger(__name__)

DEFAULT_BASE = "https://financialmodelingprep.com/stable"
INCOME_FIELDS = {
    "revenue": "revenue",
    "gross_profit": "grossProfit",
    "net_income": "netIncome",
    "eps_diluted": "epsDiluted",
}
CASH_FIELDS = {"fcf": "freeCashFlow", "ocf": "operatingCashFlow"}
BALANCE_FIELDS = {"equity": "totalStockholdersEquity", "total_debt": "totalDebt"}
_ENDPOINTS = {
    "income": "income-statement",
    "balance": "balance-sheet-statement",
    "cash": "cash-flow-statement",
}


class FMPPlanError(RuntimeError):
    """The key's plan refused the request in a way that applies to every ticker."""


class FMPSymbolError(FMPPlanError):
    """This plan does not include statements for one symbol. Other tickers can continue."""


class _Pace:
    def __init__(self, min_interval_s: float):
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.perf_counter()
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
                now = time.perf_counter()
            self._next = now + self.min_interval_s


def hard_limit_message(message: str) -> bool:
    """True when FMP is refusing every further request, not one symbol."""
    text = message.lower()
    return "limit reach" in text or ("too many requests" in text)


def tickers_due(existing: pd.DataFrame, tickers: list[str], stale_days: int = 100) -> list[str]:
    """Names with no filing date yet, or whose latest period ended more than ``stale_days`` ago.

    A small FMP plan cannot refresh the whole universe on every run. Names already
    loaded stay in the store until a new quarter should have been filed.
    """
    if existing is None or existing.empty or "filed" not in existing.columns:
        return list(tickers)
    have = existing.dropna(subset=["filed"])
    if have.empty:
        return list(tickers)
    latest = have.groupby("ticker")["period_end"].max()
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=stale_days)
    current = set(latest[latest >= cutoff].index)
    return [ticker for ticker in tickers if ticker not in current]


def fmp_api_key(env_path: Path | None = None) -> str | None:
    """Key from the environment, else from ``KEY=value`` lines in ``.env``."""
    key = os.environ.get("FMP_API_KEY", "").strip()
    if key:
        return key
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "FMP_API_KEY":
            value = value.strip().strip('"').strip("'")
            return value or None
    return None


def statements_frame(income: list, balance: list, cash: list, ticker: str) -> pd.DataFrame:
    """Merge FMP statement payloads into the store schema (one row per period end)."""
    by_date: dict[str, dict] = {}

    def take(rows: list, fields: dict[str, str], with_filed: bool) -> None:
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            period = row.get("date")
            if not period:
                continue
            rec = by_date.setdefault(str(period), {})
            for dst, src in fields.items():
                if row.get(src) is not None:
                    rec[dst] = row.get(src)
            if with_filed and not rec.get("filed"):
                filed = row.get("filingDate") or str(row.get("acceptedDate") or "")[:10]
                if filed:
                    rec["filed"] = filed

    take(income, INCOME_FIELDS, with_filed=True)
    take(balance, BALANCE_FIELDS, with_filed=True)
    take(cash, CASH_FIELDS, with_filed=True)
    if not by_date:
        return pd.DataFrame()
    df = pd.DataFrame([{"period_end": d, **rec} for d, rec in by_date.items()])
    df.insert(0, "ticker", ticker)
    df["period_end"] = pd.to_datetime(df["period_end"])
    if "filed" in df:
        df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    value_cols = [c for c in df.columns if c not in ("ticker", "period_end", "filed")]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["period_end"])
    df = df.dropna(subset=value_cols, how="all")
    return df.sort_values("period_end").reset_index(drop=True)


class FMPClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE, limit: int = 5, min_interval_s: float = 0.08):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.limit = limit
        self.session = requests.Session()
        self.pace = _Pace(min_interval_s)
        self.stopped = threading.Event()
        self.skipped: list[str] = []

    def statements(self, ticker: str, annual: bool) -> pd.DataFrame:
        period = "annual" if annual else "quarter"
        try:
            income = self._rows("income", ticker, period)
            balance = self._rows("balance", ticker, period)
            cash = self._rows("cash", ticker, period)
        except FMPSymbolError:
            if ticker not in self.skipped:
                self.skipped.append(ticker)
            log.debug("FMP plan has no statements for %s", ticker)
            return pd.DataFrame()
        return statements_frame(income, balance, cash, ticker)

    def news(self, ticker: str, start: str, end: str, page_limit: int = 50, max_pages: int = 4) -> list:
        """Stock news between ``start`` and ``end`` (YYYY-MM-DD), newest page first."""
        url = f"{self.base_url}/news/stock"
        rows: list = []
        for page in range(max_pages):
            if self.stopped.is_set():
                break
            payload = self._get(url, {
                "symbols": ticker,
                "from": start,
                "to": end,
                "limit": page_limit,
                "page": page,
            })
            if not isinstance(payload, list) or not payload:
                break
            rows.extend(row for row in payload if isinstance(row, dict))
            if len(payload) < page_limit:
                break
            oldest = min((str(row.get("publishedDate") or "9999") for row in payload if isinstance(row, dict)), default="9999")
            if oldest[:10] <= start:
                break
        return rows

    def _rows(self, kind: str, ticker: str, period: str) -> list:
        if self.stopped.is_set():
            return []
        url = f"{self.base_url}/{_ENDPOINTS[kind]}"
        params = {"symbol": ticker, "period": period, "limit": self.limit}
        payload = self._get(url, params)
        if isinstance(payload, list):
            return payload
        return []

    def _get(self, url: str, params: dict):
        last_error: Exception | None = None
        for attempt in range(4):
            if self.stopped.is_set():
                return []
            self.pace.wait()
            try:
                response = self.session.get(url, params={**params, "apikey": self.api_key}, timeout=30)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            if response.status_code == 429 or response.status_code >= 500:
                message = _safe_message(response, self.api_key)
                if hard_limit_message(message):
                    self.stopped.set()
                    raise FMPPlanError(message)
                last_error = FMPPlanError(message)
                time.sleep(1.0 * (attempt + 1))
                continue
            if response.status_code in (402, 403):
                message = _safe_message(response, self.api_key)
                # A single symbol can be outside the plan. Quota and endpoint blocks stop the run.
                if "symbol" in message.lower():
                    raise FMPSymbolError(message)
                self.stopped.set()
                raise FMPPlanError(message)
            try:
                payload = response.json()
            except ValueError as exc:
                last_error = exc
                continue
            if isinstance(payload, dict):
                message = str(payload.get("Error Message") or payload.get("message") or payload.get("error") or "")
                if message:
                    if "limit" in message.lower() or "upgrade" in message.lower() or "restricted" in message.lower():
                        self.stopped.set()
                        raise FMPPlanError(message.replace(self.api_key, "***"))
                    log.debug("FMP %s: %s", params.get("symbol"), message.replace(self.api_key, "***"))
                    return []
            response.raise_for_status()
            return payload
        if last_error:
            log.debug("FMP request failed: %s", str(last_error).replace(self.api_key, "***"))
        return []


def _safe_message(response: requests.Response, api_key: str) -> str:
    text = response.text[:300].replace(api_key, "***")
    return f"HTTP {response.status_code}: {text}"
