"""Detection boundaries, scope and authorization against real PostgreSQL windows."""

import secrets

import pytest
from sqlalchemy import update

from lens.inference import VerifiedModel
from lens.storage.ingestion import BatchStore
from lens.storage.models import PredictionRecord
from lens.storage.worker import WorkQueue
from lens.worker import InferenceWorker

from .test_worker import seed

pytestmark = [pytest.mark.postgres, pytest.mark.model]


@pytest.fixture
def health_capture(database, publisher, batch_payload):
    seed(database, publisher, batch_payload)
    worker = InferenceWorker(database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0))
    assert worker.process_once()
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(status="predicted", predicted_state="healthy")
        )
    token = secrets.token_urlsafe(32)
    store = BatchStore(database)
    store.create_publisher("health reader", "sjsu", token, permission="read")
    return {"Authorization": "Bearer " + token}


def change(database, indices, **values):
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.sample_id.in_([f"sample-{i}" for i in indices]))
            .values(**values)
        )


def test_sustained_detections_recovery_and_unknown_boundaries(api, database, health_capture):
    # 5.5s abnormal + 5.5s healthy qualifies as recovery.
    change(database, range(12), predicted_state="ib_contention")
    # Two 2.5s abnormal bursts interrupted by unavailable input never qualify.
    change(database, range(24, 37), predicted_state="ib_contention")
    change(database, [30], status="unavailable", predicted_state=None)
    change(database, range(40, 52), predicted_state="allreduce_pause")
    change(database, range(52, 60), status="unavailable", predicted_state=None)
    # Adjacent collector sessions cannot be joined to reach the threshold.
    change(database, range(60, 72), predicted_state="ib_contention")
    change(database, range(66, 72), collector_session_id="restarted-collector")
    path = "/api/v1/runs/example-run/health"
    query = {"start": 100, "end": 141}
    response = api.get(path, params=query, headers=health_capture)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["detection_count"] == 2
    assert not body["notifications_enabled"]
    assert body["snapshot"] > 0 and body["model_version"]
    states = {d["state"]: d for d in body["detections"]}
    assert states["ib_contention"]["observations"] == 12
    assert states["ib_contention"]["recovery"] == "observed"
    assert states["ib_contention"]["recovered_at"] == 106.5
    assert states["allreduce_pause"]["recovery"] == "not_observed"
    assert sum(sum(b["states"].values()) for b in body["buckets"]) == 80
    assert len(body["buckets"]) <= 2000
    # Filtering down to less than 5s of evidence must not borrow outside the window.
    narrow = api.get(path, params={"start": 101, "end": 105}, headers=health_capture).json()
    assert narrow["detection_count"] == 0
    filtered = api.get(path, params={**query, "node_id": "other"}, headers=health_capture).json()
    assert filtered["sources"] == [] and filtered["buckets"] == []
    assert filtered["detection_count"] == 0
    assert api.get(path, params=query).status_code == 401
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("other health", "other", token, permission="read")
    assert (
        api.get(path, params=query, headers={"Authorization": "Bearer " + token}).status_code == 404
    )
    assert (
        api.get(path, params={"start": 0, "end": 86401}, headers=health_capture).status_code == 422
    )


def test_gaps_never_bridge_abnormal_or_recovery_evidence(api, database, health_capture):
    change(database, range(12), predicted_state="ib_contention")
    # An otherwise long healthy segment separated by a telemetry gap is not recovery.
    change(database, range(12, 16), status="unavailable", predicted_state=None)
    # A dropped 2s of predictions splits what looks like a long abnormal period.
    change(database, range(24, 40), predicted_state="ib_contention")
    from sqlalchemy import delete

    with database.begin() as connection:
        connection.execute(
            delete(PredictionRecord).where(
                PredictionRecord.sample_id.in_([f"sample-{i}" for i in range(30, 34)])
            )
        )
    body = api.get(
        "/api/v1/runs/example-run/health", params={"start": 100, "end": 141}, headers=health_capture
    ).json()
    assert body["detection_count"] == 1
    assert body["detections"][0]["recovery"] == "not_observed"


def test_ongoing_evidence_expires_without_inventing_recovery(
    api, database, health_capture, monkeypatch
):
    change(database, range(68, 80), predicted_state="ib_contention")
    query = {"start": 100, "end": 141}
    monkeypatch.setattr("lens.storage.health.time.time", lambda: 142.0)
    body = api.get("/api/v1/runs/example-run/health", params=query, headers=health_capture).json()
    assert body["detections"][0]["recovery"] == "ongoing"
    monkeypatch.setattr("lens.storage.health.time.time", lambda: 200.0)
    body = api.get("/api/v1/runs/example-run/health", params=query, headers=health_capture).json()
    assert body["detections"][0]["recovery"] == "not_observed"
    assert body["detections"][0]["recovered_at"] is None
