"""Email the complete rebalance report written by a run."""

from __future__ import annotations

import mimetypes
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from html import escape
from pathlib import Path

from spm.config import PROJECT_ROOT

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


_REPORT_FILES = ("rebalance.md", "trades.csv", "portfolio.json", "ranking.csv")


def report_files(report_path: Path) -> list[Path]:
    """The written report and the tables saved beside it."""
    report_path = Path(report_path)
    directory = report_path.parent
    found = [path for name in _REPORT_FILES if (path := directory / name).is_file()]
    if report_path.is_file() and report_path.resolve() not in {path.resolve() for path in found}:
        found.insert(0, report_path)
    return found


def rebalance_message(report_path: Path, dry_run: bool = False) -> tuple[str, str, str]:
    """Subject, plain text, and HTML. The body is the full rebalance report."""
    report_path = Path(report_path)
    text = report_path.read_text()
    first = text.splitlines()[0] if text else ""
    prefix = "# Rebalance report: "
    date = first[len(prefix):].strip() if first.startswith(prefix) else report_path.parent.name
    subject = f"SPM rebalance report {date}"
    if dry_run:
        subject += " (dry run)"
    note = "Dry run: portfolio state was not saved.\n\n" if dry_run else ""
    plain = note + text
    html = (
        "<html><body><pre style=\"font-family: ui-monospace, monospace; white-space: pre-wrap\">"
        f"{escape(plain)}</pre></body></html>"
    )
    return subject, plain, html


def send_email(
    settings: MailSettings,
    subject: str,
    plain: str,
    html: str | None = None,
    attachments: list[Path] | None = None,
) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.mail_from
    msg["To"] = settings.mail_to
    msg.set_content(plain)
    if html:
        msg.add_alternative(html, subtype="html")
    for path in attachments or []:
        data = Path(path).read_bytes()
        kind, encoding = mimetypes.guess_type(path.name)
        if kind is None or encoding is not None:
            kind = "application/octet-stream"
        maintype, subtype = kind.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=path.name)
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
    report_path: Path,
    dry_run: bool = False,
    env_path: Path | None = None,
    settings: MailSettings | None = None,
) -> str:
    """Send the complete rebalance report and its companion files. Returns the subject."""
    settings = settings or load_mail_settings(env_path)
    report_path = Path(report_path)
    subject, plain, html = rebalance_message(report_path, dry_run=dry_run)
    send_email(settings, subject, plain, html, attachments=report_files(report_path))
    return subject
