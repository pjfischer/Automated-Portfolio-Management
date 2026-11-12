"""FMP statement rows map into the store schema, and the filing date is the availability date."""

import pandas as pd

from spm.data.fmp import FMPClient, statements_frame, tickers_due
from spm.data.fundamentals import quarterly_metrics


def test_statements_frame_merges_the_three_statements():
    income = [{
        "date": "2026-09-26",
        "filingDate": "2026-11-03",
        "revenue": 100.0,
        "grossProfit": 40.0,
        "netIncome": 20.0,
        "epsDiluted": 1.5,
    }]
    balance = [{"date": "2026-09-26", "totalStockholdersEquity": 80.0, "totalDebt": 10.0}]
    cash = [{"date": "2026-09-26", "freeCashFlow": 12.0, "operatingCashFlow": 18.0}]
    df = statements_frame(income, balance, cash, "AAPL")
    assert list(df["ticker"]) == ["AAPL"]
    assert df.loc[0, "revenue"] == 100.0
    assert df.loc[0, "equity"] == 80.0
    assert df.loc[0, "fcf"] == 12.0
    assert pd.Timestamp(df.loc[0, "filed"]) == pd.Timestamp("2026-11-03")


def test_quarterly_metrics_uses_filing_date_when_present():
    rows = []
    for i, period in enumerate(pd.date_range("2024-03-31", periods=5, freq="QE")):
        rows.append({
            "ticker": "AAPL",
            "period_end": period,
            "filed": period + pd.Timedelta(days=30),
            "revenue": 100.0 + i,
            "gross_profit": 40.0,
            "net_income": 20.0,
            "eps_diluted": 1.0,
            "fcf": 10.0,
            "equity": 80.0,
            "total_debt": 10.0,
        })
    metrics = quarterly_metrics(pd.DataFrame(rows), report_lag_days=45, periods_per_year=4)
    last = metrics.iloc[-1]
    assert pd.Timestamp(last["available"]) == pd.Timestamp(rows[-1]["filed"])
    assert pd.Timestamp(last["available"]) != pd.Timestamp(rows[-1]["period_end"]) + pd.Timedelta(days=45)


def test_symbol_outside_the_plan_does_not_stop_other_tickers():
    class _Response:
        status_code = 402
        text = "Special Endpoint : This value set for 'symbol' is not available"

        def json(self):
            return {}

        def raise_for_status(self):
            raise AssertionError("should not raise for a per-symbol 402")

    client = FMPClient("test-key", min_interval_s=0)
    client.session = type("S", (), {"get": lambda self, *a, **k: _Response()})()
    assert client.statements("BRK-B", annual=False).empty
    assert not client.stopped.is_set()
    assert client.skipped == ["BRK-B"]


def test_request_cap_stops_the_client():
    class _Response:
        status_code = 429
        text = '{"Error Message": "Limit Reach . Please upgrade your plan"}'

        def json(self):
            return {"Error Message": "Limit Reach . Please upgrade your plan"}

        def raise_for_status(self):
            raise AssertionError("quota response should stop the client")

    client = FMPClient("test-key", min_interval_s=0)
    client.session = type("S", (), {"get": lambda self, *a, **k: _Response()})()
    try:
        client.statements("AAPL", annual=False)
    except Exception as exc:  # noqa: BLE001
        assert "Limit Reach" in str(exc)
    else:
        raise AssertionError("expected the request cap to raise")
    assert client.stopped.is_set()


def test_tickers_due_skips_names_with_a_recent_filing():
    existing = pd.DataFrame({
        "ticker": ["AAPL", "MSFT"],
        "period_end": [pd.Timestamp.today().normalize() - pd.Timedelta(days=40), pd.Timestamp("2020-01-01")],
        "filed": [pd.Timestamp.today().normalize(), pd.Timestamp("2020-02-01")],
    })
    due = tickers_due(existing, ["AAPL", "MSFT", "NVDA"], stale_days=100)
    assert due == ["MSFT", "NVDA"]
