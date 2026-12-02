import secrets
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta

import pytest
from alembic import command
from sqlalchemy import func, select, update

from lens.contracts import TelemetryBatch
from lens.inference import VerifiedModel
from lens.storage.incidents import IncidentProcessor
from lens.storage.ingestion import BatchStore
from lens.storage.models import IncidentCursor, IncidentEvent, IncidentRecord, PredictionRecord
from lens.storage.worker import WorkQueue
from lens.worker import InferenceWorker

from .conftest import migration_config
from .test_worker import seed

pytestmark = [pytest.mark.postgres, pytest.mark.model]


@pytest.fixture
def capture(database, publisher, batch_payload):
    seed(database, publisher, batch_payload)
    InferenceWorker(
        database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0)
    ).process_once()
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(status="predicted", predicted_state="healthy")
        )
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.measured_at < 106.5)
            .values(predicted_state="ib_contention")
        )
    store = BatchStore(database)
    headers = {}
    for role in ("read", "operate"):
        token = secrets.token_urlsafe(32)
        store.create_publisher(role, "sjsu", token, permission=role)
        headers[role] = {"Authorization": "Bearer " + token}
    return headers


def drain(database, size=7):
    processor = IncidentProcessor(database, chunk_size=size)
    for _ in range(100):
        if not processor.process_once():
            return
    pytest.fail("Incident processor did not drain bounded work")


def test_lifecycle_context_idempotence_scope_and_acknowledgement(api, database, capture, publisher):
    drain(database)
    path = "/api/v1/runs/example-run/incidents"
    params = {"start": 100, "end": 141}
    response = api.get(path, params=params, headers=capture["read"])
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["counts"] == {"recovered": 1} and page["pending_predictions"] == 0
    incident = page["items"][0]
    assert incident["confirmed_at"] == 105.5
    assert incident["recovered_at"] == 111.5
    assert incident["evidence"]["abnormal_observations"] == 12
    windows = incident["evidence"]["confirmation_context"]["windows"]
    assert [w["seconds"] for w in windows] == [300, 600]
    assert all(w["observed_span_seconds"] == 5 and w["observations"] == 11 for w in windows)
    identifier = incident["id"]
    detail = api.get(path + "/" + identifier, headers=capture["read"]).json()
    assert {e["kind"] for e in detail["events"]} == {"suspected", "confirmed", "recovered"}
    assert detail["event_count"] == 3
    drain(database)
    assert (
        api.get(path, params=params, headers=capture["read"]).json()["items"][0]["id"] == identifier
    )
    ack = path + "/" + identifier + "/acknowledge"
    assert api.post(ack, headers=capture["read"]).status_code == 401
    assert api.post(ack, headers={"Authorization": "Bearer " + publisher[0]}).status_code == 401
    assert api.post(ack, headers=capture["operate"]).status_code == 200
    assert api.post(ack, headers=capture["operate"]).status_code == 200
    detail = api.get(path + "/" + identifier, headers=capture["read"]).json()
    assert detail["event_count"] == 4 and detail["incident"]["status"] == "recovered"
    assert detail["incident"]["acknowledged_at"]
    assert api.get(path, params=params, headers=capture["operate"]).status_code == 401
    assert (
        api.get(path, params={**params, "node_id": "missing"}, headers=capture["read"]).json()[
            "items"
        ]
        == []
    )
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("other operator", "other", token, permission="operate")
    assert api.post(ack, headers={"Authorization": "Bearer " + token}).status_code == 404
    assert (
        api.get(path, params={"start": 0, "end": 90000}, headers=capture["read"]).status_code == 422
    )


def test_rollback_does_not_leave_partial_transitions_or_advance_cursor(
    database, capture, monkeypatch
):
    processor = IncidentProcessor(database)
    original = processor._sample
    count = 0

    def fail(*args):
        nonlocal count
        original(*args)
        count += 1
        if count == 15:
            raise RuntimeError("controlled crash")

    monkeypatch.setattr(processor, "_sample", fail)
    with pytest.raises(RuntimeError):
        processor.process_once()
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(IncidentRecord)) == 0
        assert connection.scalar(select(func.count()).select_from(IncidentEvent)) == 0
        assert connection.scalar(select(func.count()).select_from(IncidentCursor)) == 0
    drain(database)
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(IncidentRecord)) == 1
        assert connection.scalar(select(func.count()).select_from(IncidentEvent)) == 3


def test_unknown_gap_late_data_and_session_restart_never_invent_recovery(api, database, capture):
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(processed_at=func.now() - timedelta(seconds=20))
        )
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.sample_id == "sample-12")
            .values(status="unavailable", predicted_state=None)
        )
        # Another 6s of abnormal evidence straddles collector restart; no confirmation.
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.measured_at >= 130)
            .values(predicted_state="ib_contention")
        )
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.measured_at >= 133)
            .values(collector_session_id="new-session")
        )
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.measured_at >= 136)
            .values(status="late_data", predicted_state=None)
        )
    drain(database)
    with database.connect() as connection:
        rows = connection.execute(select(IncidentRecord.__table__)).mappings().all()
        first = min(rows, key=lambda r: r["first_at"])
        assert first["status"] == "stale" and first["recovered_at"] is None
        assert sum(r["confirmed_at"] is not None for r in rows) == 1
        assert all(r["status"] in ("stale", "dismissed") for r in rows)
    # Open unresolved evidence must not disappear as the dashboard window moves.
    page = api.get(
        "/api/v1/runs/example-run/incidents",
        params={"start": 200, "end": 220},
        headers=capture["read"],
    ).json()
    assert page["counts"] == {"stale": 1}


def test_parallel_processors_and_replay_have_distinct_durable_identities(
    database, capture, publisher, batch_payload
):
    payload = deepcopy(batch_payload)
    payload.update(run_id="replay-run", mode="replay")
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    InferenceWorker(
        database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0)
    ).process_once()
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.sample_id.in_([s["sample_id"] for s in payload["samples"]]))
            .values(status="predicted", predicted_state="ib_contention")
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: drain(database, 20), range(2)))
    with database.connect() as connection:
        ids = connection.execute(select(IncidentRecord.id)).scalars().all()
        assert len(ids) == len(set(ids)) == 2
        assert (
            connection.scalar(
                select(func.count())
                .select_from(IncidentEvent)
                .where(IncidentEvent.kind == "confirmed")
            )
            == 1
        )


def test_incident_schema_downgrade_preserves_predictions_and_revokes_operator(database, capture):
    drain(database)
    store = BatchStore(database)
    token = capture["operate"]["Authorization"].split()[1]
    with database.connect() as connection:
        before = connection.scalar(select(func.count()).select_from(PredictionRecord))
    with database.begin() as connection:
        command.downgrade(migration_config(connection), "0005_inference_worker")
        command.upgrade(migration_config(connection), "head")
    assert store.authenticate(token, "operate") is None
    assert store.authenticate(token, "read") is None
    drain(database)
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(PredictionRecord)) == before
        assert connection.scalar(select(func.count()).select_from(IncidentRecord)) == 1


def test_stale_is_not_recovery_but_delayed_contiguous_evidence_can_recover(database, capture):
    from sqlalchemy import delete, insert

    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(processed_at=func.now() - timedelta(seconds=11))
        )
        later = [
            dict(row)
            for row in connection.execute(
                select(PredictionRecord.__table__)
                .where(PredictionRecord.measured_at >= 106.5)
                .order_by(PredictionRecord.measured_at)
            ).mappings()
        ]
        connection.execute(delete(PredictionRecord).where(PredictionRecord.measured_at >= 106.5))
    drain(database)
    with database.connect() as connection:
        incident = connection.execute(select(IncidentRecord.__table__)).mappings().one()
        assert incident["status"] == "stale" and incident["recovered_at"] is None
        identifier = incident["id"]
    with database.begin() as connection:
        connection.execute(
            insert(PredictionRecord),
            [{k: v for k, v in row.items() if k != "ingest_order"} for row in later],
        )
    drain(database)
    with database.connect() as connection:
        incident = connection.execute(select(IncidentRecord.__table__)).mappings().one()
        assert incident["id"] == identifier and incident["status"] == "recovered"
        events = (
            connection.execute(select(IncidentEvent.kind).order_by(IncidentEvent.sequence))
            .scalars()
            .all()
        )
        assert events == ["suspected", "confirmed", "stale", "recovered"]


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize("boundary", [105, 106.5])
def test_freshly_processed_incident_survives_batch_boundary_but_expires_on_silence(
    database, capture, resume, boundary
):
    from sqlalchemy import delete, insert

    with database.begin() as c:
        later = [
            dict(row)
            for row in c.execute(
                select(PredictionRecord.__table__)
                .where(PredictionRecord.measured_at >= boundary)
                .order_by(PredictionRecord.measured_at)
            ).mappings()
        ]
        c.execute(delete(PredictionRecord).where(PredictionRecord.measured_at >= boundary))
    drain(database)
    with database.connect() as c:
        incident = c.execute(select(IncidentRecord.__table__)).mappings().one()
        assert incident["status"] == ("suspected" if boundary == 105 else "confirmed")
        assert incident["confirmed_at"] == (None if boundary == 105 else 105.5)
    if resume:
        with database.begin() as c:
            c.execute(
                insert(PredictionRecord),
                [{k: v for k, v in row.items() if k != "ingest_order"} for row in later],
            )
        drain(database)
        with database.connect() as c:
            result = c.execute(select(IncidentRecord.__table__)).mappings().one()
            assert result["id"] == incident["id"] and result["status"] == "recovered"
            assert result["confirmed_at"] == 105.5
    else:
        with database.begin() as c:
            c.execute(
                update(PredictionRecord).values(processed_at=func.now() - timedelta(seconds=11))
            )
        drain(database)
        with database.connect() as c:
            assert c.scalar(select(IncidentRecord.status)) == (
                "dismissed" if boundary == 105 else "stale"
            )
