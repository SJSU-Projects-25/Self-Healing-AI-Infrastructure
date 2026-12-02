"""Optional TLS SMTP delivery of fresh live incident confirmations and recoveries."""

import argparse
import json
import logging
import smtplib
import ssl
import time
from datetime import UTC, datetime, timedelta
from email.headerregistry import Address
from email.message import EmailMessage
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert

from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.ingestion import BatchStore
from lens.storage.models import EmailDelivery, IncidentEvent, IncidentRecord, Run


class MailSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    host: str = Field(min_length=1, max_length=253)
    port: int = Field(default=587, ge=1, le=65535)
    tls: Literal["starttls", "tls"] = "starttls"
    username: str | None = None
    password_file: Path | None = None
    sender: str
    recipient: str
    cluster_id: str = Field(min_length=1, max_length=128)

    @field_validator("sender", "recipient")
    @classmethod
    def mailbox(cls, value):
        if len(value) > 254 or any(c in value for c in "\r\n"):
            raise ValueError("Supply a single email address")
        address = Address(addr_spec=value)
        if not address.username or not address.domain:
            raise ValueError("Supply a single email address")
        return value

    @model_validator(mode="after")
    def credentials(self):
        if bool(self.username) != bool(self.password_file):
            raise ValueError("SMTP username and password_file must be configured together")
        return self


def send_email(settings, message):
    context = ssl.create_default_context()
    smtp_type = smtplib.SMTP_SSL if settings.tls == "tls" else smtplib.SMTP
    options = {"context": context} if settings.tls == "tls" else {}
    with smtp_type(settings.host, settings.port, timeout=10, **options) as smtp:
        if settings.tls == "starttls":
            smtp.ehlo()
            smtp.starttls(context=context)
            smtp.ehlo()
        if settings.username:
            smtp.login(settings.username, settings.password_file.read_text().strip())
        refused = smtp.send_message(message)
        if refused:
            raise smtplib.SMTPRecipientsRefused(refused)


class EmailProcessor:
    def __init__(self, engine, settings, *, sender=send_email):
        self.engine, self.settings, self.sender = engine, settings, sender

    def process_once(self):
        d, e, i, r = (m.__table__ for m in (EmailDelivery, IncidentEvent, IncidentRecord, Run))
        with self.engine.begin() as connection:
            # Serialize the short SMTP attempt across replicas; receipts survive restarts.
            if not connection.scalar(text("SELECT pg_try_advisory_xact_lock(176923011)")):
                return False
            now = connection.scalar(select(func.now()))
            fresh = now.timestamp() - 300
            events = (
                connection.execute(
                    select(e.c.id)
                    .join(i, e.c.incident_id == i.c.id)
                    .join(r, i.c.run_pk == r.c.id)
                    .where(
                        r.c.mode == "live",
                        r.c.cluster_id == self.settings.cluster_id,
                        e.c.kind.in_(("confirmed", "recovered")),
                        or_(
                            e.c.kind == "recovered",
                            e.c.detail["reason"].astext == "sustained_abnormal_evidence",
                        ),
                        e.c.measured_at.between(fresh, now.timestamp()),
                        e.c.recorded_at.between(now - timedelta(seconds=300), now),
                        ~select(d.c.event_id)
                        .where(d.c.event_id == e.c.id, d.c.recipient == self.settings.recipient)
                        .exists(),
                    )
                    .order_by(e.c.sequence)
                    .limit(100)
                )
                .scalars()
                .all()
            )
            for event_id in events:
                connection.execute(
                    insert(d)
                    .values(event_id=event_id, recipient=self.settings.recipient)
                    .on_conflict_do_nothing()
                )
            row = (
                connection.execute(
                    select(
                        d,
                        e.c.kind,
                        e.c.measured_at,
                        e.c.recorded_at,
                        i.c.node_id,
                        i.c.gpu_index,
                        i.c.fault,
                        i.c.model_version,
                        r.c.run_id,
                        r.c.job_id,
                    )
                    .join(e, d.c.event_id == e.c.id)
                    .join(i, e.c.incident_id == i.c.id)
                    .join(r, i.c.run_pk == r.c.id)
                    .where(
                        d.c.recipient == self.settings.recipient,
                        r.c.cluster_id == self.settings.cluster_id,
                        d.c.status == "pending",
                        d.c.next_attempt_at <= now,
                    )
                    .order_by(e.c.sequence)
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                return bool(events)
            key = (d.c.event_id == row["event_id"], d.c.recipient == row["recipient"])
            if row["measured_at"] < now.timestamp() - 3600 or row["attempts"] >= 10:
                connection.execute(update(d).where(*key).values(status="expired"))
                return True
            message = EmailMessage()
            message["From"], message["To"] = self.settings.sender, self.settings.recipient
            message["Subject"] = f"LENS: {row['fault']} {row['kind']} — job {row['job_id']}"
            message["Message-ID"] = f"<lens-{row['event_id']}@{self.settings.sender.split('@')[1]}>"
            observed = datetime.fromtimestamp(row["measured_at"], UTC).isoformat()
            message.set_content(
                f"Training communication issue {row['kind']}.\n\n"
                f"Job: {row['job_id']}\nRun: {row['run_id']}\n"
                f"Node: {row['node_id']}, GPU {row['gpu_index']}\n"
                f"Model pattern: {row['fault']}\nObserved (UTC): {observed}\n"
                f"Model version: {row['model_version']}\n\n"
                "Open your LENS dashboard to inspect measurements and incident evidence.\n"
                "This is an experimental classification, not proof of the root cause.\n"
            )
            values = dict(attempts=row["attempts"] + 1)
            try:
                self.sender(self.settings, message)
                values.update(status="sent", sent_at=now, last_error=None)
            except Exception as error:
                # Exception text can contain SMTP credentials or recipient details.
                values.update(
                    last_error=type(error).__name__,
                    next_attempt_at=now + timedelta(seconds=min(300, 5 * 2 ** row["attempts"])),
                )
                logging.warning("Email attempt failed: %s", type(error).__name__)
            connection.execute(update(d).where(*key).values(**values))
            return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    settings = MailSettings.model_validate(json.loads(args.config.read_text()))
    engine = make_engine(Settings.from_env())
    try:
        if not BatchStore(engine).ready():
            raise ValueError("Migrate the database before starting email delivery")
        worker = EmailProcessor(engine, settings)
        while True:
            try:
                if worker.process_once():
                    continue
                if args.once:
                    return 0
            except Exception as error:
                logging.error("Email transaction rolled back: %s", type(error).__name__)
                if args.once:
                    return 1
            time.sleep(2)
    except KeyboardInterrupt:
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
