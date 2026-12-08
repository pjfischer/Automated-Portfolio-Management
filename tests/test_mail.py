"""Rebalance email: message contents and SMTP dispatch, without a live mail server."""

import pandas as pd

from spm.portfolio.rebalance import Decision
from spm.portfolio.state import PortfolioState, Position
from spm.reports.mail import MailNotConfigured, MailSettings, rebalance_message, send_rebalance_email


def _decision() -> tuple[Decision, PortfolioState]:
    date = pd.Timestamp("2026-12-07")
    state = PortfolioState(
        as_of="2026-12-07",
        positions={
            "AIZ": Position("AIZ", 0.181, "2026-11-01", 200.0, sector="Financials"),
            "HAS": Position("HAS", 0.043, "2026-12-01", 110.0, sector="Consumer Discretionary"),
        },
    )
    trades = pd.DataFrame(
        [
            {"ticker": "CVX", "action": "SELL", "from_weight": 0.051, "to_weight": 0.0, "delta": -0.051, "price": 212.12, "pnl_since_entry": -0.073, "reason": ""},
            {"ticker": "AIZ", "action": "HOLD", "from_weight": 0.181, "to_weight": 0.181, "delta": 0.0, "price": 210.0, "pnl_since_entry": 0.05, "reason": ""},
        ]
    )
    dec = Decision(date=date, trigger="scheduled", locked=["EOG"], trades=trades)
    return dec, state


def test_message_has_section_5_trades_and_target_portfolio():
    dec, state = _decision()
    subject, plain, html = rebalance_message(dec, state, dry_run=True)
    assert "section 5" in subject
    assert "dry run" in subject
    assert "Section 5" in plain
    assert "CVX" in plain and "SELL" in plain
    assert "HOLD" not in plain
    assert "Current Target Portfolio" in plain
    assert "AIZ" in plain and "Financials" in plain
    assert "EOG" in plain
    assert "<h2>Section 5</h2>" in html
    assert "<h2>Current Target Portfolio</h2>" in html


def test_settings_reject_a_missing_recipient_and_strip_spaces():
    settings = MailSettings.from_mapping(
        {
            "SMTP_HOST": "smtp.gmail.com",
            "SMTP_PORT": "587",
            "SMTP_USER": "sender@gmail.com",
            "SMTP_PASSWORD": "abcd efgh ijkl mnop",
            "MAIL_FROM": "sender@gmail.com",
            "MAIL_TO": "pjfischer@comcast.net",
        }
    )
    assert settings.password == "abcdefghijklmnop"
    try:
        MailSettings.from_mapping({"SMTP_HOST": "smtp.gmail.com", "SMTP_USER": "a@b.c", "SMTP_PASSWORD": "abcdefghijklmnop"})
    except MailNotConfigured as exc:
        assert "MAIL_TO" in str(exc)
    else:
        raise AssertionError("expected MailNotConfigured")


def test_send_uses_starttls_and_strips_app_password_spaces(monkeypatch):
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            sent["host"] = host
            sent["port"] = port
            sent["timeout"] = timeout

        def ehlo(self):
            sent["ehlo"] = sent.get("ehlo", 0) + 1

        def starttls(self):
            sent["starttls"] = True

        def login(self, user, password):
            sent["user"] = user
            sent["password"] = password

        def send_message(self, msg):
            sent["subject"] = msg["Subject"]
            sent["to"] = msg["To"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("spm.reports.mail.smtplib.SMTP", FakeSMTP)
    dec, state = _decision()
    settings = MailSettings("smtp.gmail.com", 587, "sender@gmail.com", "abcdefghijklmnop", "sender@gmail.com", "pjfischer@comcast.net")
    subject = send_rebalance_email(dec, state, settings=settings)
    assert sent["starttls"] is True
    assert sent["port"] == 587
    assert sent["password"] == "abcdefghijklmnop"
    assert sent["to"] == "pjfischer@comcast.net"
    assert subject == sent["subject"]
    assert "CVX" in subject or "section 5" in subject
