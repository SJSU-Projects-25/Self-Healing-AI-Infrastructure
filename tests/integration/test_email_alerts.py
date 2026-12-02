from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from lens.email_alerts import EmailProcessor, MailSettings
from lens.storage.models import EmailDelivery, IncidentEvent, Run

from .test_incidents import capture, drain  # noqa: F401

pytestmark = [pytest.mark.postgres, pytest.mark.model, pytest.mark.usefixtures("capture")]


def config():
    return MailSettings(
        host="smtp.example.org",
        sender="lens@example.org",
        recipient="operator@example.org",
        cluster_id="sjsu",
    )


def fresh_live(database):
    with database.begin() as c:
        now = c.scalar(select(func.now()))
        c.execute(update(Run).values(mode="live"))
        c.execute(update(IncidentEvent).values(measured_at=now.timestamp() - 5, recorded_at=now))


def test_live_email_retry_restart_and_deduplication(database):
    drain(database)
    fresh_live(database)
    received = []

    def fail(settings, message):
        raise OSError("private SMTP response must never be stored")

    worker = EmailProcessor(database, config(), sender=fail)
    assert worker.process_once()
    with database.begin() as c:
        row = (
            c.execute(select(EmailDelivery.__table__).where(EmailDelivery.attempts == 1))
            .mappings()
            .one()
        )
        assert row["status"] == "pending" and row["last_error"] == "OSError"
        c.execute(update(EmailDelivery).values(next_attempt_at=c.scalar(select(func.now()))))
    restarted = EmailProcessor(database, config(), sender=lambda s, m: received.append(m))
    for _ in range(5):
        restarted.process_once()
    assert len(received) == 2
    assert {m["To"] for m in received} == {"operator@example.org"}
    assert len({m["Message-ID"] for m in received}) == 2
    assert "example-job" in received[0].get_content()
    assert not restarted.process_once()
    with database.connect() as c:
        assert (
            c.scalar(
                select(func.count())
                .select_from(EmailDelivery)
                .where(EmailDelivery.status == "sent")
            )
            == 2
        )


def test_replay_old_future_and_other_cluster_never_email(database):
    drain(database)
    received = []
    worker = EmailProcessor(database, config(), sender=lambda s, m: received.append(m))
    assert not worker.process_once()  # replay
    fresh_live(database)
    with database.begin() as c:
        c.execute(update(Run).values(cluster_id="other"))
    assert not worker.process_once()
    with database.begin() as c:
        now = c.scalar(select(func.now()))
        c.execute(update(Run).values(cluster_id="sjsu"))
        c.execute(update(IncidentEvent).values(measured_at=now.timestamp() + 60))
    assert not worker.process_once()
    with database.begin() as c:
        c.execute(update(IncidentEvent).values(measured_at=now.timestamp() - 400))
    assert not worker.process_once()
    assert not received


def test_failed_email_expires_without_blocking_incident_processing(database):
    drain(database)
    fresh_live(database)

    def fail(settings, message):
        raise TimeoutError()

    worker = EmailProcessor(database, config(), sender=fail)
    assert worker.process_once()
    with database.begin() as c:
        now = c.scalar(select(func.now()))
        c.execute(
            update(EmailDelivery).values(next_attempt_at=now - timedelta(seconds=1), attempts=10)
        )
    assert worker.process_once()
    assert worker.process_once()
    with database.connect() as c:
        assert (
            c.scalar(
                select(func.count())
                .select_from(EmailDelivery)
                .where(EmailDelivery.status == "expired")
            )
            == 2
        )


def test_stale_contiguous_resume_does_not_send_another_confirmation(database):
    from uuid import uuid4

    from sqlalchemy import insert

    from lens.storage.models import IncidentRecord

    drain(database)
    fresh_live(database)
    with database.begin() as c:
        incident_id = c.scalar(select(IncidentRecord.id))
        now = c.scalar(select(func.now()))
        c.execute(
            insert(IncidentEvent).values(
                id=uuid4(),
                incident_id=incident_id,
                kind="confirmed",
                measured_at=now.timestamp() - 1,
                detail={"reason": "contiguous_evidence_resumed"},
            )
        )
    received = []
    worker = EmailProcessor(database, config(), sender=lambda s, m: received.append(m))
    for _ in range(5):
        worker.process_once()
    assert len(received) == 2  # Initial confirmation and recovery only.
