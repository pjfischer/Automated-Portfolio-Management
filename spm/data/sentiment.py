"""News sentiment from the last two weeks of headlines.

Each ``spm update-data`` run reads Financial Modeling Prep stock news for the
universe, scores the headline and blurb with a financial word list, and appends
``fundamentals/news/<date>.parquet``. The score is the average tone of articles
published in the lookback window (default 14 days). Names with no articles are
left missing so the factor weight is renormalised. History starts on the first
run that saves a file; older backtest dates do not have this signal.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from spm.data.fmp import FMPClient, FMPPlanError, FMPSymbolError, fmp_api_key

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z]+")
_NEGATIONS = frozenset({
    "not", "no", "never", "neither", "nor", "without",
    "dont", "doesnt", "didnt", "wont", "cant", "isnt", "wasnt", "werent",
    "hasnt", "havent", "hadnt", "couldnt", "shouldnt", "wouldnt",
})
# Whole-word lists. A headline is (positives - negatives) / (positives + negatives).
_POSITIVE = frozenset({
    "beat", "beats", "beating", "beaten", "surge", "surged", "surges",
    "upgrade", "upgraded", "upgrades", "record", "profit", "profits", "profitable",
    "growth", "strong", "stronger", "gain", "gains", "gained", "rally", "rallied",
    "bullish", "outperform", "outperformed", "outperformance", "raised", "raises",
    "buyback", "approval", "approved", "breakthrough", "soar", "soared", "soars",
    "jump", "jumped", "jumps", "optimistic", "expand", "expansion", "dividend",
    "upside", "recover", "recovery", "rebound", "rebounded", "boost", "boosted",
    "boosts", "success", "successful", "win", "wins", "won", "improve", "improved",
    "improvement", "exceeds", "exceeded", "accelerate", "accelerated", "innovation",
    "innovative", "overweight", "buy", "bull", "optimistic", "strength",
})
_NEGATIVE = frozenset({
    "miss", "misses", "missed", "downgrade", "downgraded", "downgrades",
    "lawsuit", "fraud", "probe", "investigation", "decline", "declined", "declines",
    "fall", "falls", "fell", "drop", "drops", "dropped", "weak", "weaker", "weakness",
    "loss", "losses", "lost", "bearish", "underperform", "underperformed",
    "warning", "warn", "warns", "recall", "recalled", "layoff", "layoffs",
    "bankrupt", "bankruptcy", "default", "defaults", "plunge", "plunged", "plunges",
    "slump", "slumped", "disappointing", "disappointed", "disappointment",
    "delay", "delayed", "delays", "penalty", "penalties", "halt", "halted",
    "crash", "crashed", "cut", "cuts", "cutting", "lowered", "shrink", "shrinks",
    "deteriorated", "worse", "worst", "shortfall", "impairment", "litigation",
    "sued", "suing", "resign", "resigns", "resignation", "ousted", "collapse",
    "collapsed", "crisis", "fail", "failed", "fails", "failure", "underweight",
    "sell", "bear", "slowdown", "scandal", "violation", "fine", "fines",
})


def score_text(text: str) -> float:
    """Tone of one headline in [-1, 1]. Neutral or empty text is 0."""
    if not text or not str(text).strip():
        return 0.0
    cleaned = str(text).lower().replace("n't", " not ")
    pos = neg = 0
    negate = 0
    for tok in _WORD.findall(cleaned):
        if tok in _NEGATIONS:
            negate = 3
            continue
        hit = 1 if tok in _POSITIVE else -1 if tok in _NEGATIVE else 0
        if hit:
            if negate:
                hit = -hit
            if hit > 0:
                pos += 1
            else:
                neg += 1
            negate = 0
            continue
        if negate:
            negate -= 1
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def score_articles(rows: list[dict], start: pd.Timestamp, end: pd.Timestamp, min_articles: int = 1) -> tuple[float, int]:
    """Mean tone of articles published in ``[start, end]`` inclusive.

    Returns ``(nan, count)`` when fewer than ``min_articles`` fall in the window.
    """
    start = pd.Timestamp(start)
    end_excl = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    seen: set[tuple[str, str]] = set()
    scores: list[float] = []
    for row in rows or []:
        published = pd.to_datetime(row.get("publishedDate"), errors="coerce")
        if pd.isna(published) or published < start or published >= end_excl:
            continue
        title = str(row.get("title") or "").strip()
        body = str(row.get("text") or "").strip()
        text = f"{title}. {body}".strip(". ").strip()
        key = (text.lower(), str(published))
        if not text or key in seen:
            continue
        seen.add(key)
        scores.append(score_text(text))
    count = len(scores)
    if count < min_articles:
        return float("nan"), count
    return float(np.mean(scores)), count


def news_point_in_time(directory: Path, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Wide panel of the latest saved ``news_sentiment`` as of each date."""
    panel = pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=float)
    directory = Path(directory)
    if not directory.exists():
        return panel
    files = sorted(directory.glob("*.parquet"))
    pieces = []
    for path in files:
        try:
            day = pd.Timestamp(path.stem)
        except ValueError:
            continue
        df = pd.read_parquet(path)
        if "news_sentiment" not in df or "ticker" not in df:
            continue
        s = df.drop_duplicates("ticker", keep="last").set_index("ticker")["news_sentiment"].reindex(tickers)
        s.name = day
        pieces.append(s)
    if not pieces:
        return panel
    wide = pd.concat(pieces, axis=1).T
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.reindex(dates.union(wide.index)).ffill().reindex(dates).astype(float)


def _save(directory: Path, scores: pd.DataFrame, day: pd.Timestamp) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pd.Timestamp(day).date()}.parquet"
    new = scores.loc[:, ["ticker", "news_sentiment", "news_count"]].copy()
    new["as_of"] = pd.Timestamp(day)
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates("ticker", keep="last")
    new.to_parquet(path, index=False)
    return path


def update_news_sentiment(cfg, tickers: list[str], client: FMPClient | None = None) -> pd.DataFrame:
    """Fetch and save today's news sentiment. Returns the rows written this call."""
    sent_cfg = cfg.factors.get("sentiment") or {}
    lookback = int(sent_cfg.get("lookback_days", 14))
    min_articles = int(sent_cfg.get("min_articles", 1))
    page_limit = int(sent_cfg.get("page_limit", 50))
    max_pages = int(sent_cfg.get("max_pages", 4))
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=lookback)

    if client is None:
        key = fmp_api_key()
        if not key:
            log.warning("news sentiment skipped: FMP_API_KEY is not set")
            return pd.DataFrame(columns=["ticker", "news_sentiment", "news_count"])
        fmp_cfg = cfg.data.get("fmp") or {}
        client = FMPClient(
            key,
            base_url=str(fmp_cfg.get("base_url", "https://financialmodelingprep.com/stable")),
            min_interval_s=float(fmp_cfg.get("min_interval_s", 0.08)),
        )
    if client.stopped.is_set():
        log.warning("news sentiment skipped: FMP request cap already reached")
        return pd.DataFrame(columns=["ticker", "news_sentiment", "news_count"])

    rows = []
    for i, ticker in enumerate(tickers, 1):
        if client.stopped.is_set():
            break
        try:
            articles = client.news(ticker, start.date().isoformat(), end.date().isoformat(), page_limit, max_pages)
        except FMPSymbolError:
            log.debug("no FMP news for %s", ticker)
            articles = []
        except FMPPlanError as exc:
            log.warning("news sentiment stopped after %d/%d tickers: %s", i - 1, len(tickers), exc)
            break
        tone, count = score_articles(articles, start, end, min_articles)
        rows.append({"ticker": ticker, "news_sentiment": tone, "news_count": count})
        if i % 50 == 0:
            log.info("news sentiment: %d/%d", i, len(tickers))

    frame = pd.DataFrame(rows, columns=["ticker", "news_sentiment", "news_count"])
    if frame.empty:
        return frame
    directory = cfg.resolve(cfg.paths.data_dir) / "fundamentals" / "news"
    path = _save(directory, frame, end)
    covered = int(frame["news_sentiment"].notna().sum())
    log.info("news sentiment %s: %d/%d tickers with articles -> %s", end.date(), covered, len(frame), path)
    return frame
