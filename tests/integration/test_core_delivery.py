"""Exercise recorded measurements through the actual model and incident pipeline."""

import csv
import hashlib
import json
import secrets
from pathlib import Path

import pytest

from lens.contracts.legacy import adapt_legacy_batch
from lens.inference import VerifiedModel
from lens.storage.incidents import IncidentProcessor
from lens.storage.ingestion import BatchStore
from lens.storage.worker import WorkQueue
from lens.worker import InferenceWorker

pytestmark = [pytest.mark.postgres, pytest.mark.model]
FIXTURE = Path(__file__).parents[1] / "fixtures/core_contention_90538.csv"


def test_recorded_data_reaches_real_predictions_recovered_incident_and_reader_api(
    api,
    database,
    publisher,
):
    provenance = json.loads(FIXTURE.with_suffix(".json").read_text())
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == provenance["fixture_sha256"]
    with FIXTURE.open(newline="") as handle:
        rows = [
            {
                key: value if key == "node_id" else float(value) if value else None
                for key, value in row.items()
            }
            for row in csv.DictReader(handle)
        ]
    run_id = "core-recorded-proof"
    batches = []
    for offset in range(0, len(rows), 10):
        samples = rows[offset : offset + 10]
        batch = adapt_legacy_batch(
            json.dumps(
                {
                    "schema_version": "health-v1",
                    "run_id": run_id,
                    "batch_sequence": offset // 10 + 1,
                    "batch_start_timestamp": samples[0]["timestamp"],
                    "batch_end_timestamp": samples[-1]["timestamp"],
                    "samples": samples,
                }
            ).encode(),
            cluster_id="sjsu",
            job_id="90538",
            legacy_gpu_index=0,
        )
        batches.append(batch)
        response = api.post(
            "/api/v1/batches",
            content=batch.model_dump_json(),
            headers={
                "Authorization": "Bearer " + publisher[0],
                "Content-Type": "application/json",
            },
        )
        assert response.status_code == 202, response.text
    model = VerifiedModel()
    worker = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    for _ in range(len(batches)):
        assert worker.process_once()
    assert not worker.process_once()
    processor = IncidentProcessor(database)
    for _ in range(20):
        if not processor.process_once():
            break
    else:
        pytest.fail("Recorded incident processing did not drain")
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("core reader", "sjsu", token, permission="read")
    headers = {"Authorization": "Bearer " + token}
    query = {"start": rows[0]["timestamp"] - 1, "end": rows[-1]["timestamp"] + 1}
    path = "/api/v1/runs/" + run_id
    prediction = api.get(path + "/predictions", params=query, headers=headers).json()
    assert prediction["summary"]["processed_count"] == len(rows)
    assert prediction["summary"]["states"]["ib_contention"] >= 10
    assert prediction["summary"]["states"]["healthy"] >= 10
    assert prediction["queue"] == {
        "pending": 0,
        "processing": 0,
        "completed": len(batches),
        "failed": 0,
        "oldest_pending_seconds": None,
    }
    incidents = api.get(path + "/incidents", params=query, headers=headers).json()
    assert incidents["mode"] == "replay" and not incidents["external_notifications_enabled"]
    assert incidents["pending_predictions"] == 0
    assert incidents["counts"] == {"recovered": 1}
    incident = incidents["items"][0]
    assert incident["fault"] == "ib_contention"
    assert incident["recovered_at"] > incident["confirmed_at"]
    assert incident["evidence"]["step_sources"] == ["legacy_replay_proxy"]
    history = api.get(path + "/incidents/" + incident["id"], headers=headers).json()
    assert {event["kind"] for event in history["events"]} == {"suspected", "confirmed", "recovered"}
    assert history["event_count"] == 3
    # A retry traverses ingestion and the worker without duplicating predictions or incidents.
    retried = api.post(
        "/api/v1/batches",
        content=batches[-1].model_dump_json(),
        headers={
            "Authorization": "Bearer " + publisher[0],
            "Content-Type": "application/json",
        },
    )
    assert retried.status_code == 200 and not worker.process_once()
    assert not processor.process_once()
    assert (
        api.get(path + "/incidents", params=query, headers=headers).json()["items"][0]["id"]
        == incident["id"]
    )
