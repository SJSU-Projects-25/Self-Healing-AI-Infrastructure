import json
import secrets
from copy import deepcopy

import pytest
from alembic import command
from sqlalchemy import func, select

from lens.contracts import BatchReceipt, parse_batch
from lens.publisher import DeliveryError, Publisher
from lens.storage.ingestion import BatchStore
from lens.storage.models import BatchRecord, Run, TrainingStepRecord

from .conftest import migration_config

pytestmark = pytest.mark.postgres


def reader(database, cluster="sjsu"):
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("step reader", cluster, token, permission="read")
    return {"Authorization": "Bearer " + token}


def test_completed_steps_are_unique_causal_and_independent_of_poll_counts(
    api, database, publisher, batch_payload, progress_payload
):
    progress_payload.update(window_end=115.0)
    template = progress_payload["events"][0]
    progress_payload["events"] = []
    for rank in range(2):
        for sequence in range(1, 11):
            completed_at = 100.0 + sequence * 0.5
            duration = 100.0 if rank == 0 else 200.0
            event = {
                **template,
                "rank": rank,
                "node_id": "g8" if rank == 0 else "g9",
                "event_id": f"r{rank}-s{sequence}",
                "step_sequence": sequence,
                "completed_at": completed_at,
                "started_at": completed_at - duration / 1000,
                "duration_ms": duration,
                "quality": "warmup" if sequence <= 2 else "valid",
            }
            if rank == 1 and sequence == 3:
                event.update(quality="clock_adjusted", started_at=90.0)
            progress_payload["events"].append(event)
    headers = {"Authorization": "Bearer " + publisher[0]}
    # Progress may arrive before the node telemetry, without fabricating GPU samples.
    assert api.post("/api/v1/batches", json=progress_payload, headers=headers).status_code == 202
    assert api.post("/api/v1/batches", json=progress_payload, headers=headers).status_code == 200
    progress_payload["batch_sequence"] = 2
    assert api.post("/api/v1/batches", json=progress_payload, headers=headers).status_code == 202
    access = reader(database)
    path = "/api/v1/runs/example-run/investigation"
    params = {"start": 100.0, "end": 106.0}
    body = api.get(path, params=params, headers=access).json()
    assert body["samples"] == 0
    summary = body["training"]
    assert summary["event_count"] == 20 and summary["valid_count"] == 15
    assert summary["warmup_count"] == 4 and summary["clock_adjusted_count"] == 1
    assert summary["p95_ms"] == 200.0
    assert summary["ranks"][0]["items_per_measured_second"] == 160.0
    assert summary["ranks"][1]["items_per_measured_second"] == 80.0
    detail = api.get("/api/v1/runs/example-run", headers=access).json()["run"]
    assert detail["progress_count"] == 20
    assert {source["node_id"] for source in detail["training_sources"]} == {"g8", "g9"}
    assert (
        api.get(path, params={"start": 100.0, "end": 101.0}, headers=access).json()["training"][
            "event_count"
        ]
        == 2
    )
    scoped = api.get(path, params={**params, "node_id": "g8"}, headers=access).json()["training"]
    assert scoped["event_count"] == 10 and len(scoped["ranks"]) == 1
    assert api.get(path, params=params, headers=reader(database, "other")).status_code == 404
    assert api.get(path, params=params, headers=headers).status_code == 401
    assert api.post("/api/v1/batches", json=batch_payload, headers=headers).status_code == 202
    after = api.get(path, params=params, headers=access).json()
    assert after["samples"] == 1 and after["training"]["event_count"] == 20
    assert "step-gap" not in {finding["id"] for finding in after["findings"]}
    assert (
        api.get(path, params={**params, "gpu_index": 0}, headers=access).json()["training"] is None
    )
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(TrainingStepRecord)) == 20
        run = connection.execute(select(Run.__table__)).mappings().one()
        assert run["progress_count"] == 20 and run["sample_count"] == 1 and run["batch_count"] == 3


def test_step_conflicts_missing_ranks_and_migration_restore(
    api, database, publisher, progress_payload
):
    headers = {"Authorization": "Bearer " + publisher[0]}
    assert api.post("/api/v1/batches", json=progress_payload, headers=headers).status_code == 202
    changed = deepcopy(progress_payload)
    changed["batch_sequence"] = 2
    changed["events"][0]["items_processed"] = 32
    assert api.post("/api/v1/batches", json=changed, headers=headers).status_code == 409
    changed["events"][0] = {**progress_payload["events"][0], "event_id": "replacement-id"}
    assert api.post("/api/v1/batches", json=changed, headers=headers).status_code == 409
    access = reader(database)
    path = "/api/v1/runs/example-run/investigation"
    params = {"start": 100.0, "end": 105.0}
    summary = api.get(path, params=params, headers=access).json()["training"]
    assert summary["missing_ranks"] == [
        {"training_session_id": "training-1", "rank": 1, "node_id": "g9"}
    ]
    with database.begin() as connection:
        assert connection.scalar(select(func.count()).select_from(BatchRecord)) == 1
        digest = connection.scalar(select(BatchRecord.payload_hash))
        command.downgrade(migration_config(connection), "0003_gpu_context")
        command.upgrade(migration_config(connection), "head")
        assert connection.scalar(select(BatchRecord.payload_hash)) == digest
        assert connection.scalar(select(func.count()).select_from(TrainingStepRecord)) == 1
    restored = api.get(path, params=params, headers=access).json()["training"]
    # A rebuilt projection allocates new internal ingestion sequence values.
    assert restored["snapshot"] > 0
    assert {k: v for k, v in restored.items() if k != "snapshot"} == {
        k: v for k, v in summary.items() if k != "snapshot"
    }


def test_progress_publisher_recovers_lost_durable_receipt(
    api, database, publisher, progress_payload, tmp_path
):
    batch = parse_batch(json.dumps(progress_payload).encode())
    token = tmp_path / "token"
    token.write_text(publisher[0])
    statuses = []

    def send(endpoint, credential, value):
        response = api.post(
            "/api/v1/batches",
            json=value.model_dump(mode="json"),
            headers={"Authorization": "Bearer " + credential},
        )
        statuses.append(response.status_code)
        assert response.status_code in (200, 202)
        if len(statuses) == 1:
            raise DeliveryError("reply lost after commit", retryable=True)
        return BatchReceipt.model_validate(response.json())

    state = tmp_path / "publisher.db"
    first = Publisher("https://example.test/api/v1/batches", token, state, send=send)
    with pytest.raises(DeliveryError):
        first.deliver(batch)
    first.close()
    resumed = Publisher("https://example.test/api/v1/batches", token, state, send=send)
    assert resumed.deliver(batch) == "duplicate"
    assert resumed.deliver(batch) == "already_acknowledged"
    resumed.close()
    assert statuses == [202, 200]
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(TrainingStepRecord)) == 1
