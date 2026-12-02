import secrets
from datetime import UTC, datetime

import pytest
from sqlalchemy import update

from lens.storage.ingestion import BatchStore
from lens.storage.models import Run
from lens.storage.retention import RetentionProcessor
from lens.storage.workspace import history, overview

from .test_retention import NOW, drain, prepare

pytestmark = [pytest.mark.postgres, pytest.mark.model]


def test_live_scope_freshness_pipeline_and_summary_history(api, database, publisher, batch_payload):
    prepare(database, publisher, batch_payload)
    # Fresh receipts cannot turn an old observation into a reporting device.
    with database.begin() as connection:
        connection.execute(update(Run).values(mode="live", last_received_at=datetime.now(UTC)))
    workspace = overview(database, "sjsu")
    assert len(workspace["sources"]) == 1
    assert not workspace["sources"][0]["reporting"]
    assert workspace["sources"][0]["prediction"]["predicted_state"] == "healthy"
    assert overview(database, "other")["sources"] == []
    before = history(database, "sjsu", start=0, end=300, run_id="example-run")
    assert sum(row["observations"] for row in before["points"]) == 80
    drain(database)
    assert RetentionProcessor(database).process_once(now=NOW)
    after = history(database, "sjsu", start=0, end=300, run_id="example-run")
    assert sum(row["observations"] for row in after["points"]) == 80
    assert after["bucket_seconds"] == 300
    assert after["points"][0]["metrics"]["gpu_util_pct"]["mean"] == 90
    store = BatchStore(database)
    token = secrets.token_urlsafe(32)
    store.create_publisher("reader", "sjsu", token, permission="read")
    headers = {"Authorization": "Bearer " + token}
    assert api.get("/api/v1/cluster", headers=headers).status_code == 200
    assert api.get("/api/v1/cluster").status_code == 401
    assert (
        api.get("/api/v1/cluster", headers={"Authorization": "Bearer " + publisher[0]}).status_code
        == 401
    )
    response = api.get(
        "/api/v1/runs/example-run/history", params={"start": 0, "end": 300}, headers=headers
    )
    assert response.status_code == 200, response.text
    assert response.json()["points"][0]["observations"] == 80
    assert (
        api.get(
            "/api/v1/cluster/history", params={"start": 0, "end": 32 * 86400}, headers=headers
        ).status_code
        == 422
    )


def test_critical_detail_not_double_counted_and_replay_excluded(database, publisher, batch_payload):
    prepare(database, publisher, batch_payload)
    with database.begin() as connection:
        connection.execute(update(Run).values(mode="replay"))
    assert overview(database, "sjsu")["sources"] == []
    assert history(database, "sjsu", start=0, end=300)["points"] == []
    drain(database)
    assert RetentionProcessor(database).process_once(now=NOW)
    assert (
        sum(
            row["observations"]
            for row in history(database, "sjsu", start=0, end=300, run_id="example-run")["points"]
        )
        == 80
    )


def test_publisher_finalization_is_scoped_idempotent_and_preserves_retries(
    api, database, publisher, batch_payload
):
    from lens.contracts import TelemetryBatch

    payload = prepare(database, publisher, batch_payload)
    path = "/api/v1/runs/example-run/collection"
    headers = {"Authorization": "Bearer " + publisher[0]}
    assert api.post(path, json={"state": "stopped"}, headers=headers).status_code == 200
    assert api.post(path, json={"state": "stopped"}, headers=headers).status_code == 200
    assert api.post(path, json={"state": "failed"}, headers=headers).status_code == 409
    assert api.post(path, json={"state": "other"}, headers=headers).status_code == 422
    assert (
        api.post(
            "/api/v1/batches",
            content=TelemetryBatch.model_validate(payload).model_dump_json(),
            headers={**headers, "Content-Type": "application/json"},
        ).status_code
        == 200
    )
    payload["batch_sequence"] += 1
    assert api.post("/api/v1/batches", json=payload, headers=headers).status_code == 409
    other = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("other", "other", other)
    assert (
        api.post(
            path, json={"state": "stopped"}, headers={"Authorization": "Bearer " + other}
        ).status_code
        == 404
    )
