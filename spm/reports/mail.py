"""Email the rebalance trade list and the current target portfolio."""

from __future__ import annotations

import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from html import escape
from pathlib import Path

import pandas as pd

from spm.config import PROJECT_ROOT
from spm.portfolio.rebalance import Decision
from spm.portfolio.state import PortfolioState

_MAIL_KEYS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "MAIL_FROM", "MAIL_TO")


class MailNotConfigured(Exception):
    """SMTP settings are missing, so the rebalance result was not emailed."""


class MailError(Exception):
    """The message was built, but the mail server rejected it."""


@dataclass(frozen=True)
class MailSettings:
    host: str
    port: int
    user: str
    password: str
    mail_from: str
    mail_to: str

    @classmethod
    def from_mapping(cls, values: dict[str, str]) -> "MailSettings":
        host = values.get("SMTP_HOST", "").strip()
        user = values.get("SMTP_USER", "").strip()
        # Gmail shows an app password as four groups. Spaces are not part of it.
        password = "".join(values.get("SMTP_PASSWORD", "").split())
        mail_from = values.get("MAIL_FROM", "").strip() or user
        mail_to = values.get("MAIL_TO", "").strip()
        port_text = values.get("SMTP_PORT", "").strip() or "587"
        missing = [
            name
            for name, present in (
                ("SMTP_HOST", host),
                ("SMTP_USER", user),
                ("SMTP_PASSWORD", password),
                ("MAIL_TO", mail_to),
            )
            if not present
        ]
        if missing:
            raise MailNotConfigured("missing " + ", ".join(missing))
        try:
            port = int(port_text)
        except ValueError as exc:
            raise MailNotConfigured(f"SMTP_PORT is not an integer: {port_text}") from exc
        return cls(host, port, user, password, mail_from, mail_to)


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        out[name.strip()] = value.strip().strip('"').strip("'")
    return out


def load_mail_settings(env_path: Path | None = None) -> MailSettings:
    """Process environment wins over the project ``.env`` file."""
    file_vals = read_env_file(env_path or (PROJECT_ROOT / ".env"))
    values = {key: file_vals.get(key, "") for key in _MAIL_KEYS}
    for key in _MAIL_KEYS:
        if os.environ.get(key, "").strip():
            values[key] = os.environ[key].strip()
    return MailSettings.from_mapping(values)


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def _pct(value, signed: bool = False) -> str:
    if _blank(value):
        return ""
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def _price(value) -> str:
    if _blank(value):
        return ""
    return f"{value:,.2f}"


def _text_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "(none)"
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    def fmt(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
    return "\n".join([fmt(headers), fmt(["-" * w for w in widths]), *[fmt(row) for row in rows]])


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>")
    if not body:
        body.append(f"<tr><td colspan='{len(headers)}'>(none)</td></tr>")
    return (
        "<table border='1' cellpadding='4' cellspacing='0'>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _trade_rows(dec: Decision) -> list[list[str]]:
    trades = dec.trades
    if trades is None or trades.empty:
        return []
    active = trades[trades["action"] != "HOLD"]
    rows = []
    for _, row in active.iterrows():
        rows.append(
            [
                str(row["ticker"]),
                str(row["action"]),
                _pct(row["from_weight"]),
                _pct(row["to_weight"]),
                _pct(row["delta"], signed=True),
                _price(row["price"]),
                _pct(row.get("pnl_since_entry"), signed=True),
                str(row.get("reason") or ""),
            ]
        )
    return rows


def _portfolio_rows(dec: Decision, state: PortfolioState) -> list[list[str]]:
    rows = []
    for ticker, pos in sorted(state.positions.items(), key=lambda kv: -kv[1].weight):
        rows.append(
            [
                ticker,
                f"{pos.weight:.1%}",
                pos.sector,
                pos.entry_date,
                f"{pos.entry_price:,.2f}",
                str(pos.holding_days(dec.date)),
            ]
        )
    return rows


_TRADE_HEADERS = ["ticker", "action", "from", "to", "change", "price", "pnl", "reason"]
_PORTFOLIO_HEADERS = ["ticker", "weight", "sector", "entry date", "entry price", "days held"]


def rebalance_message(dec: Decision, state: PortfolioState, dry_run: bool = False) -> tuple[str, str, str]:
    """Subject, plain text, and HTML for the section-5 trades and target book."""
    date = pd.Timestamp(dec.date).date()
    subject = f"SPM {date}: section 5 and current target portfolio"
    if dry_run:
        subject += " (dry run)"
    exits = ", ".join(f"{e.ticker} ({e.reason})" for e in dec.exits) or "none"
    harvests = ", ".join(f"{h.sell} -> {h.replacement or 'optimizer'}" for h in dec.harvests) or "none"
    locked = ", ".join(dec.locked) or "none"
    trade_rows = _trade_rows(dec)
    portfolio_rows = _portfolio_rows(dec, state)
    if dec.trigger == "none":
        summary = "No scheduled rebalance is due and no emergency exit fired. No trades."
    elif not trade_rows:
        summary = "The rebalance ran and every weight change was below the trade threshold. No trades."
    else:
        summary = f"{len(trade_rows)} trade(s) to move from the current book to the target portfolio."

    lines = [
        f"Spark Portfolio Manager  {date}",
        "Dry run: nothing was saved." if dry_run else "Live run: portfolio state was saved.",
        "",
        "Section 5",
        summary,
        f"Trigger: {dec.trigger}",
        f"Exits: {exits}",
        f"Tax-loss harvests: {harvests}",
        f"Locked (held under the minimum): {locked}",
        f"One-way turnover: {dec.turnover:.1%}",
    ]
    if dec.notes:
        lines.append("Notes: " + "; ".join(dec.notes))
    lines.extend(["", _text_table(_TRADE_HEADERS, trade_rows), "", "Current Target Portfolio", "", _text_table(_PORTFOLIO_HEADERS, portfolio_rows)])
    plain = "\n".join(lines)

    html = f"""\
<html><body>
<p><strong>Spark Portfolio Manager {escape(str(date))}</strong><br>
{escape("Dry run: nothing was saved." if dry_run else "Live run: portfolio state was saved.")}</p>
<h2>Section 5</h2>
<p>{escape(summary)}</p>
<ul>
<li>Trigger: {escape(dec.trigger)}</li>
<li>Exits: {escape(exits)}</li>
<li>Tax-loss harvests: {escape(harvests)}</li>
<li>Locked (held under the minimum): {escape(locked)}</li>
<li>One-way turnover: {dec.turnover:.1%}</li>
</ul>
{_html_table(_TRADE_HEADERS, trade_rows)}
<h2>Current Target Portfolio</h2>
{_html_table(_PORTFOLIO_HEADERS, portfolio_rows)}
</body></html>
"""
    return subject, plain, html


def send_email(settings: MailSettings, subject: str, plain: str, html: str | None = None) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.mail_from
    msg["To"] = settings.mail_to
    msg.set_content(plain)
    if html:
        msg.add_alternative(html, subtype="html")
    try:
        if settings.port == 465:
            with smtplib.SMTP_SSL(settings.host, settings.port, timeout=30) as smtp:
                smtp.login(settings.user, settings.password)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(settings.host, settings.port, timeout=30) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(settings.user, settings.password)
                smtp.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        err = exc.smtp_error.decode("utf-8", "replace") if isinstance(exc.smtp_error, bytes) else str(exc.smtp_error)
        raise MailError(f"SMTP login failed ({exc.smtp_code} {err.splitlines()[0]})") from exc
    except (OSError, smtplib.SMTPException) as exc:
        raise MailError(f"{type(exc).__name__}: {exc}") from exc


def send_rebalance_email(
    dec: Decision,
    state: PortfolioState,
    dry_run: bool = False,
    env_path: Path | None = None,
    settings: MailSettings | None = None,
) -> str:
    """Send the section-5 trades and target portfolio. Returns the subject."""
    settings = settings or load_mail_settings(env_path)
    subject, plain, html = rebalance_message(dec, state, dry_run=dry_run)
    send_email(settings, subject, plain, html)
    return subject
