"""Headline tone and the point-in-time news panel."""

import numpy as np
import pandas as pd

from spm.data.sentiment import news_point_in_time, score_articles, score_text


def test_positive_and_negative_headlines():
    assert score_text("Apple beats estimates and raises its dividend") > 0
    assert score_text("Company misses estimates and cuts guidance") < 0


def test_negation_flips_the_next_tone_word():
    assert score_text("The company did not beat estimates") < 0


def test_words_inside_other_words_do_not_count():
    assert score_text("The mission continues and the window is open") == 0.0


def test_window_keeps_only_the_lookback():
    rows = [
        {"title": "Name beats estimates", "text": "", "publishedDate": "2026-11-20 10:00:00"},
        {"title": "Name files for bankruptcy", "text": "", "publishedDate": "2026-11-01 10:00:00"},
    ]
    tone, count = score_articles(rows, pd.Timestamp("2026-11-10"), pd.Timestamp("2026-11-24"))
    assert count == 1
    assert tone > 0


def test_duplicate_headline_is_counted_once():
    rows = [
        {"title": "Name beats estimates", "text": "Strong profit", "publishedDate": "2026-11-20 10:00:00"},
        {"title": "Name beats estimates", "text": "Strong profit", "publishedDate": "2026-11-20 10:00:00"},
        {"title": "Name misses estimates", "text": "", "publishedDate": "2026-11-21 10:00:00"},
    ]
    tone, count = score_articles(rows, pd.Timestamp("2026-11-10"), pd.Timestamp("2026-11-24"))
    assert count == 2
    assert tone == 0.0


def test_no_articles_stays_missing():
    tone, count = score_articles([], pd.Timestamp("2026-11-10"), pd.Timestamp("2026-11-24"))
    assert count == 0
    assert np.isnan(tone)


def test_panel_uses_the_latest_saved_score(tmp_path):
    day = pd.Timestamp("2026-11-20")
    pd.DataFrame({
        "ticker": ["AAA", "BBB"],
        "news_sentiment": [0.5, np.nan],
        "news_count": [3, 0],
        "as_of": day,
    }).to_parquet(tmp_path / "2026-11-20.parquet", index=False)
    dates = pd.bdate_range("2026-11-19", "2026-11-24")
    panel = news_point_in_time(tmp_path, dates, ["AAA", "BBB"])
    assert np.isnan(panel.loc[pd.Timestamp("2026-11-19"), "AAA"])
    assert panel.loc[pd.Timestamp("2026-11-20"), "AAA"] == 0.5
    assert panel.loc[pd.Timestamp("2026-11-24"), "AAA"] == 0.5
    assert np.isnan(panel["BBB"]).all()
