# Spark Portfolio Manager

GPU-accelerated factor portfolio manager for the NVIDIA DGX Spark (GB10). It ranks an
S&P 500 + NASDAQ 100 universe on momentum / quality / growth / analyst-revision / low-volatility
factors, solves a cardinality-constrained maximum-Sharpe portfolio of 7-10 names on the GPU,
enforces a 7-day holding period, emergency-exit and tax-aware rules, and emits a manual trade list.
A daily backtest engine runs the same rules module over 2008-2025.

Signals only: no broker integration. Each run writes `reports/<date>/rebalance.md`,
`trades.csv` and `portfolio.json` for you to execute.

## Pipeline

```
yfinance OHLCV + FMP statements + 14-day news tone  ->  universe filter (cap > $2B, ADV > $10M, px > $10)
   -> GPU factor engine (CuPy): momentum ex-5d, 60/90d vol, ROE/margins/FCF, revenue/EPS growth, EPS revisions, news sentiment
   -> risk filters: ann. vol <= 50%, sector caps 30%
   -> Ledoit-Wolf covariance + expected-return tilt
   -> GPU optimizer: every 7..10-name subset of the top 20 candidates (556,206 subsets) solved at once
   -> rules: 7-day cycle, min hold, 3% trade threshold, exits, tax-loss harvesting, wash-sale guard
   -> rebalance.md / trades.csv / portfolio.json
```

## Setup

```bash
cd ~/spark-portfolio-manager
uv venv --python 3.12 && uv pip install -e ".[cuda13,dev]"    # cupy-cuda13x + torch cu130 (aarch64 wheels)
uv pip install -e ".[cuopt]"                                   # optional: cuOpt LP solver for the mean-CVaR objective
.venv/bin/spm --help
```

Everything is configured in [`config/default.yaml`](config/default.yaml); every CLI command accepts `--config`.
Financial statements (income, balance sheet, cash flow) come from Financial Modeling Prep when
`FMP_API_KEY` is set. Put the key in `.env` in the project root (gitignored), not in the yaml.
The same file holds the Gmail settings `spm rebalance` uses to email the complete
`rebalance.md` report, with `trades.csv`, `portfolio.json`, and `ranking.csv` attached:
`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `MAIL_FROM`, and `MAIL_TO`.
`SMTP_PASSWORD` is a Gmail app password (16 lowercase letters; spaces are removed).
This plan returns the latest 5 quarterly and 5 annual statements per ticker and has a small
daily request cap, so `spm update-data` fetches only names that are missing or whose newest
period is older than `fmp.stale_days` (100), and it stops when the cap is hit. Run it again
after the cap resets to fill in the rest. The filing date is when a figure becomes available.
A few symbols (notably `BRK-B`, `GOOG`, and some short tickers) are outside the plan and keep
whatever statement history is already stored. Prices, market cap, EPS revisions and earnings
surprises still come from yfinance. Set `data.statement_source: yfinance` to skip FMP.

## Commands

| Command | What it does |
|---|---|
| `spm update-data` | Download/refresh constituents, OHLCV (incremental), 13-week T-bill rate, a yfinance fundamentals snapshot (market cap, EPS trend/revisions, revenue estimates, earnings history), FMP quarterly + annual statements, and a news-sentiment score from the last 14 days of FMP headlines. Each run appends a dated snapshot, building a point-in-time history going forward. |
| `spm rank [--date] [--preset basic\|advanced]` | Print the composite factor ranking. |
| `spm rebalance [--force] [--dry-run]` | Saturday job. Decides whether the 7-day rebalance is due or an emergency exit fired; if so runs the optimizer and writes the report. Persists `data/state/portfolio.json`. Emails the complete rebalance report on every run, including a run that finds no trades are due. |
| `spm check-exits` | Weekday close job. Evaluates trend break (close < 100-DMA and 20d relative strength < 0), stop-loss (-15% from entry) and earnings miss; writes `exits.md`. |
| `spm backtest [--start --end --preset --max-names --interval --objective]` | Daily backtest; writes `backtest.md`, `equity.csv/png`, `trades.csv`, `holdings.csv`, `metrics.json`. |
| `spm sweep [--workers N]` | Grid over presets / max names / interval / threshold with walk-forward selection. |

`scripts/cron.example` has a Saturday 06:00 data refresh and rebalance, which sends that report, and a weekday 17:00 exit check
(`crontab scripts/cron.example` installs it). The weekday exit check writes `exits.md` and does not send mail.

## Notebook

`notebooks/portfolio_walkthrough.ipynb` drives the same modules interactively: data coverage,
GPU factor ranking and its stability, candidate correlation, the subset optimizer with an
efficient-frontier scatter, a dry-run rebalance for today, a backtest with equity/drawdown/sector
charts, and the latest report. Install the kernel once with
`uv pip install -e ".[notebook]" && .venv/bin/python -m ipykernel install --user --name spm --display-name "Python (spm)"`,
then open the notebook in Cursor/JupyterLab and select the **Python (spm)** kernel.

## Design notes

**Factor presets.** `basic` = 40% momentum / 20% quality / 20% growth / 20% low-vol.
`advanced` (default) = 40% momentum / 20% quality / 10% growth / 10% revisions / 10% news sentiment / 10% low-vol.
News sentiment is the average tone of Financial Modeling Prep headlines and blurbs published in the previous 14 days (`factors.sentiment`). A name with no articles is left missing and the other weights are renormalised for that name.
Momentum is the mean z-score of 3/6/12-month returns ending 5 trading days ago; each component
is winsorised at 3 sigma and z-scored cross-sectionally over the eligible universe. When a factor
is unavailable for a cell the remaining weights are renormalised.

**Expected returns.** `mu = rf + k * z_composite * sigma_i + 0.02 * z_earnings_momentum + 0.03 * z_trend`,
with `k` calibrated so the top-ranked name maps to 18%. It is a rank-preserving tilt for the
optimizer, not a forecast.

**Optimizer.** With a 15% position cap a fully invested portfolio needs at least 7 names, so the
feasible cardinalities are 7-10 (the config's 5-10 range is reduced automatically). All
C(20,7)+...+C(20,10) = 556,206 subsets are solved simultaneously by a fused CUDA kernel
(`spm/optimize/kernels.py`): one thread per subset runs 200 projected-gradient steps on the
Sharpe ratio with box constraints, a sector-cap penalty and a turnover penalty against the current
book. The best feasible subset is re-solved exactly with cvxpy (convex max-Sharpe reformulation
with sector caps). `--objective mean_cvar` swaps the final re-solve for a scenario-based mean-CVaR
LP (uses cuOpt through cvxpy if installed).

**Rules.** Scheduled rebalance every 7 calendar days, checked Saturday morning so the trades can be placed Monday. Positions held < 7 days are forced into
the optimizer's subset (cannot be sold) unless an emergency exit fires. Current holdings still
ranked in the top 40 stay in the optimizer's candidate set so the turnover penalty can keep them;
holdings that fall further are dropped as deteriorating. Trades with |weight change| <= 3% are
suppressed. Tax-loss harvesting sells positions down more than 10%, rotates into the best-ranked
different company in the same sector, and blocks repurchase for 30 days. Emergency exits are
checked daily and only replace the exited name (everything else is held).

## Backtest 2008-2025 (advanced preset, 10 names, 14-day cycle, 10 bps/side)

Run: `spm backtest --start 2008-01-01 --end 2025-12-31`. Report in `reports/backtest_2008-01-02_2025-12-31_advanced_k10_i14/`.

| Metric | Strategy | SPY |
|---|---|---|
| CAGR | 15.6% | 11.0% |
| Annual volatility | 21.1% | 20.0% |
| Sharpe | 0.73 | 0.56 |
| Sortino | 0.69 | 0.53 |
| Max drawdown | -47.9% | -51.9% |
| Calmar | 0.33 | 0.21 |
| Monthly win rate | 61% | 67% |
| Beta / alpha | 0.75 / 7.2% | |
| One-way annual turnover | 6.9x | |
| Closed-trade win rate | 49% (avg +4.0%) | |
| Rebalances / exits / harvests | 469 / 191 / 65 | |

Yearly: beats SPY in 13 of 18 years; worst relative years 2009 (-22%), 2016 (-15%), 2023 (-13%).
Wall time 178 s, of which 159 s is the optimizer (469 rebalances x 556k subsets).

![equity](reports/backtest_2008-01-02_2025-12-31_advanced_k10_i14/equity.png)

### Caveats you must read before trusting these numbers

* **Survivorship bias.** The universe is today's S&P 500 + NASDAQ 100 constituents. Companies
  that were removed (bankruptcies, acquisitions, decline) are missing from 2008-2020, which
  inflates returns, especially in the early years and for a momentum strategy. Point-in-time
  constituents would require a paid data source.
* **Fundamentals only cover recent years.** FMP on this plan returns 5 quarterly and 5 annual
  statements per ticker. A figure becomes available on its filing date (a 45/90-day lag is the
  fallback when the filing date is missing). Older statement rows already in the store are kept.
  Before that history the composite is momentum + low-vol only (weights renormalised). Analyst
  revisions and EPS surprises still come only from dated yfinance snapshots, so they enter the
  backtest from the first snapshot date. News sentiment likewise enters only from the first
  `data/fundamentals/news/<date>.parquet` written by `update-data`.
* **Earnings disaster rule.** Revenue-miss detection compares reported revenue against the
  consensus estimate captured in a prior snapshot, so it only works for quarters after the first
  snapshot. Until then the EPS surprise from `earnings_history` (< -10%) is used as a proxy.
  Guidance cuts are not available from yfinance at all.
* Trades fill at the adjusted close of the decision day; 10 bps per side; no slippage model,
  no taxes, dividends included through adjusted closes.
* Turnover is high (6.9x one-way per year). Raising `rebalance.min_weight_change` or
  `optimizer.turnover_penalty`, or using `interval_days: 28`, reduces it; see `spm sweep`.

### Parameter sweep (`spm sweep --workers 4`, 8 grid points, 9 minutes)

Full-period 2008-2025 results per grid point (`reports/sweep/grid.csv`):

| Config | CAGR | Sharpe | Max DD | Turnover / yr |
|---|---|---|---|---|
| advanced, 8 names, 28-day | 19.0% | 0.85 | -45% | 4.9x |
| basic, 8 names, 14-day | 17.4% | 0.82 | -41% | 6.2x |
| basic, 10 names, 14-day | 16.3% | 0.80 | -44% | 6.7x |
| advanced, 10 names, 28-day | 16.8% | 0.78 | -47% | 5.6x |
| basic, 10 names, 28-day | 15.2% | 0.74 | -39% | 5.5x |
| basic, 8 names, 28-day | 15.5% | 0.74 | -41% | 5.1x |
| advanced, 10 names, 14-day (default) | 15.6% | 0.73 | -48% | 6.9x |
| advanced, 8 names, 14-day | 15.7% | 0.72 | -46% | 6.2x |

Walk-forward (select the best config by Sharpe over the prior 4 years, trade it for the next
year, 2012-2025): CAGR 24.0%, Sharpe 1.16, max drawdown -36%. The selector settled on
`advanced, 8 names, 28-day` from 2019 onward. The walk-forward figure excludes 2008-2011 (used as
the first training window), which is part of why it is higher than any full-period row. The
fewer-names / longer-cycle configurations win mainly by cutting turnover; the differences between
rows are within what survivorship bias alone could produce, so treat the ordering as indicative.

## GPU vs CPU on the GB10

| Stage | GPU (GB10) | CPU (20-core Grace) | Notes |
|---|---|---|---|
| 556,206-subset max-Sharpe solve | 0.4 s (fused CuPy kernel) | 55 s (batched torch, CPU) | 138x; identical argmax, weights within 1e-3 |
| Factor panel, 4,986 days x 515 names, all factors | 0.6 s | 1.05 s | small panel; mostly memory bound |
| Ledoit-Wolf covariance, 20 assets | - | 0.1 ms | too small for the GPU, routed to NumPy |
| Ledoit-Wolf covariance, 500 assets | 76 ms | | full-universe covariance |
| Full 18-year backtest | 178 s | ~3.5 h (extrapolated) | optimizer dominates |

Set `SPM_FORCE_CPU=1` to run the whole pipeline on NumPy/CPU torch (used by the parity tests).

## Tests

```bash
.venv/bin/python -m pytest -q
```

19 tests: GPU factor ops vs pandas (lagged returns, rolling vol/mean, z-scores, composite
renormalisation), Ledoit-Wolf vs scikit-learn, optimizer constraint satisfaction (cardinality,
5-15% bounds, sector caps, must-hold, turnover penalty), fused CUDA kernel vs torch reference,
and rule scenarios (stop-loss and trend-break detection, min-hold lock, exit-only replacement,
3% threshold, wash-sale block, state round-trip).

## Layout

```
config/default.yaml         all tunables
spm/accel.py                CuPy/NumPy backend switch, timers
spm/data/                   universe.py, prices.py, fundamentals.py, loader.py
spm/factors/                ops.py (panel ops), engine.py (FactorEngine, rank_table)
spm/risk/                   covariance.py, expected_returns.py, filters.py
spm/optimize/               kernels.py (CUDA), max_sharpe_gpu.py (enumeration, cvxpy re-solve, mean-CVaR)
spm/portfolio/              state.py, context.py, exits.py, tax.py, rebalance.py (step)
spm/backtest/               engine.py, metrics.py, sweep.py
spm/reports/report.py       markdown / csv / json writers
spm/cli.py                  typer CLI (entry point `spm`)
scripts/cron.example
tests/
```
