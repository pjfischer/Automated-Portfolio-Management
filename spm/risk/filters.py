"""Pre-optimisation risk filters: volatility cap, liquidity, sector caps."""

from __future__ import annotations

import pandas as pd

from spm.config import Config


def sector_cap_for(cfg: Config, sector: str) -> float:
    caps = cfg.risk.sector_caps
    return float(caps.get(sector, caps.get("default", 1.0)))


def select_candidates(
    scores: pd.Series,
    vol_ann: pd.Series,
    eligible: pd.Series,
    sectors: pd.Series,
    cfg: Config,
    n_candidates: int | None = None,
    blocklist: set[str] | None = None,
    max_per_sector: int | None = None,
) -> pd.DataFrame:
    """Return the top-N candidates after hard filters.

    Sector caps are enforced later by the optimizer; here we only cap the number
    of names per sector so a single sector cannot crowd out the candidate list
    (``max_per_sector`` defaults to floor(cap / min_weight)).
    """
    n = n_candidates or int(cfg.optimizer.n_candidates)
    max_vol = float(cfg.risk.max_annual_vol)
    df = pd.DataFrame({"score": scores}).dropna()
    df["vol_ann"] = vol_ann.reindex(df.index)
    df["sector"] = sectors.reindex(df.index).fillna("Unknown")
    df["eligible"] = eligible.reindex(df.index).fillna(False).astype(bool)
    df = df[df["eligible"] & (df["vol_ann"] <= max_vol) & df["vol_ann"].notna()]
    if blocklist:
        df = df[~df.index.isin(blocklist)]
    df = df.sort_values("score", ascending=False)
    min_w = float(cfg.optimizer.min_weight)
    out_rows = []
    counts: dict[str, int] = {}
    for tkr, row in df.iterrows():
        cap = sector_cap_for(cfg, row["sector"])
        limit = max_per_sector or max(1, int(cap / min_w + 1e-9))
        if counts.get(row["sector"], 0) >= limit:
            continue
        counts[row["sector"]] = counts.get(row["sector"], 0) + 1
        out_rows.append(tkr)
        if len(out_rows) >= n:
            break
    return df.loc[out_rows]


def passes_hard_filters(ticker: str, vol_ann: float, eligible: bool, cfg: Config) -> bool:
    return bool(eligible) and pd.notna(vol_ann) and vol_ann <= float(cfg.risk.max_annual_vol)
