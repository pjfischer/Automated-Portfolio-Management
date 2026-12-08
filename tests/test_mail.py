"""Rebalance email: the complete report and SMTP dispatch, without a live mail server."""

from pathlib import Path

from spm.reports.mail import MailNotConfigured, MailSettings, rebalance_message, send_rebalance_email

_REPORT = """# Rebalance report: 2026-12-07

**Trigger:** `scheduled`

## Trades

| ticker | action |
|---|---|
| CVX | SELL |

## Target portfolio

| ticker | weight |
|---|---|
| AIZ | 18.1% |

## Top of the factor ranking

| ticker | composite |
|---|---|
| AIZ | 1.20 |
"""


def _write_report(tmp_path: Path) -> Path:
    report = tmp_path / "rebalance.md"
    report.write_text(_REPORT)
    (tmp_path / "trades.csv").write_text("ticker,action\nCVX,SELL\n")
    (tmp_path / "portfolio.json").write_text("{}\n")
    return report


def test_message_is_the_complete_report(tmp_path):
    report = _write_report(tmp_path)
    subject, plain, html = rebalance_message(report, dry_run=True)
    assert subject == "SPM rebalance report 2026-12-07 (dry run)"
    assert plain.startswith("Dry run: portfolio state was not saved.")
    assert "## Top of the factor ranking" in plain
    assert "AIZ" in plain and "CVX" in plain
    assert "## Top of the factor ranking" in html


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


def test_send_uses_starttls_and_attaches_the_report_files(monkeypatch, tmp_path):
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
            sent["from"] = msg["From"]
            sent["plain"] = msg.get_body(preferencelist=("plain",)).get_content()
            sent["files"] = [part.get_filename() for part in msg.iter_attachments()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("spm.reports.mail.smtplib.SMTP", FakeSMTP)
    report = _write_report(tmp_path)
    settings = MailSettings("smtp.gmail.com", 587, "paul.dgx.spark@gmail.com", "abcdefghijklmnop", "paul.dgx.spark@gmail.com", "pjfischer@comcast.net")
    subject = send_rebalance_email(report, settings=settings)
    assert sent["starttls"] is True
    assert sent["port"] == 587
    assert sent["password"] == "abcdefghijklmnop"
    assert sent["from"] == "paul.dgx.spark@gmail.com"
    assert sent["to"] == "pjfischer@comcast.net"
    assert subject == sent["subject"] == "SPM rebalance report 2026-12-07"
    assert "## Target portfolio" in sent["plain"]
    assert sent["files"] == ["rebalance.md", "trades.csv", "portfolio.json"]
