"""Parameter sweep with walk-forward selection.

Every grid point is backtested once over the full period (the GPU optimizer
makes each run cheap). Walk-forward then re-uses those daily return series:
for each test year, the grid point with the best Sharpe over the preceding
``train_years`` is selected and its test-year returns are chained into a single
out-of-sample curve. This gives an honest estimate of what parameter
selection would have delivered without re-running the engine per window.
"""

from __future__ import annotations

import itertools
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from spm.backtest import metrics as M
from spm.config import Config, deep_update, load_config

log = logging.getLogger(__name__)


def grid_points(cfg: Config) -> list[dict]:
    sw = cfg.sweep
    pts = []
    for preset, k, interval, thr in itertools.product(sw.presets, sw.max_names, sw.interval_days, sw.min_weight_change):
        pts.append({"preset": preset, "max_names": int(k), "interval_days": int(interval), "min_weight_change": float(thr)})
    return pts


def _cfg_for(base_path: str | None, base_cfg: Config, p: dict) -> Config:
    ov = {
        "factors": {"preset": p["preset"]},
        "optimizer": {"max_names": p["max_names"]},
        "rebalance": {"interval_days": p["interval_days"], "min_weight_change": p["min_weight_change"]},
    }
    return Config(deep_update(dict(base_cfg), ov))


def _run_point(args) -> tuple[dict, pd.Series, dict]:
    base_cfg_dict, p, start, end = args
    import warnings

    warnings.filterwarnings("ignore")
    from spm.backtest.engine import run_backtest
    from spm.data.loader import load_market_data
    from spm.factors.engine import FactorEngine

    cfg = _cfg_for(None, Config(base_cfg_dict), p)
    md = load_market_data(cfg)
    panel = FactorEngine(cfg).compute(md)
    res = run_backtest(cfg, md, panel=panel, start=start, end=end)
    return p, res.returns, {**res.metrics, "rebalances": res.n_rebalances, "exits": res.n_exits}


def run_sweep(cfg: Config, start: str | None, end: str | None, workers: int = 1, out_dir: Path | None = None):
    pts = grid_points(cfg)
    log.info("sweep: %d grid points", len(pts))
    results: list[tuple[dict, pd.Series, dict]] = []
    if workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for r in ex.map(_run_point, [(dict(cfg), p, start, end) for p in pts]):
                results.append(r)
                log.info("done %s Sharpe=%.2f", r[0], r[2]["Sharpe"])
    else:
        # share data/factor panels across points within one process
        import warnings

        warnings.filterwarnings("ignore")
        from spm.backtest.engine import run_backtest
        from spm.data.loader import load_market_data
        from spm.factors.engine import FactorEngine

        md = load_market_data(cfg)
        panels: dict[str, object] = {}
        for p in pts:
            c = _cfg_for(None, cfg, p)
            if p["preset"] not in panels:
                panels[p["preset"]] = FactorEngine(c).compute(md)
            res = run_backtest(c, md, panel=panels[p["preset"]], start=start, end=end)
            results.append((p, res.returns, {**res.metrics, "rebalances": res.n_rebalances, "exits": res.n_exits}))
            log.info("done %s Sharpe=%.2f CAGR=%.1f%% MaxDD=%.1f%%", p, res.metrics["Sharpe"], 100 * res.metrics["CAGR"], 100 * res.metrics["MaxDrawdown"])

    rows = []
    rets = {}
    for i, (p, r, m) in enumerate(results):
        key = f"{p['preset']}_k{p['max_names']}_i{p['interval_days']}_t{p['min_weight_change']}"
        rows.append({"id": key, **p, **{k: v for k, v in m.items() if not isinstance(v, dict)}})
        rets[key] = r
    table = pd.DataFrame(rows).set_index("id").sort_values("Sharpe", ascending=False)
    R = pd.DataFrame(rets)

    # walk-forward selection
    train_years = int(cfg.sweep.train_years)
    years = sorted(set(R.index.year))
    wf_rows = []
    wf_ret = []
    for y in years[train_years:]:
        train = R[(R.index.year >= y - train_years) & (R.index.year < y)]
        test = R[R.index.year == y]
        if train.empty or test.empty:
            continue
        sh = train.apply(lambda s: M.sharpe(s))
        best = sh.idxmax()
        wf_ret.append(test[best])
        wf_rows.append({"test_year": y, "selected": best, "train_sharpe": sh.max(), "test_return": float((1 + test[best]).prod() - 1), "test_sharpe": M.sharpe(test[best])})
    wf = pd.DataFrame(wf_rows).set_index("test_year") if wf_rows else pd.DataFrame()
    if wf_ret:
        wf_series = pd.concat(wf_ret).sort_index()
        wf_summary = M.summarize(wf_series)
        wf.attrs["summary"] = wf_summary
        log.info("walk-forward summary: %s", {k: round(v, 3) for k, v in wf_summary.items()})
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / "grid.csv")
        R.to_csv(out_dir / "returns.csv")
        wf.to_csv(out_dir / "walk_forward.csv")
        if wf_ret:
            pd.Series(wf.attrs["summary"]).to_json(out_dir / "walk_forward_summary.json", indent=2)
    return table, wf
